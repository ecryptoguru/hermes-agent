"""The host-only room listing reads served profile stores, without taking ownership."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import hosted_rooms
from gateway.session_authorities import SessionAuthorities
from gateway.owner_identity import principal_subject
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import StoreUnavailable
from persistence.gateway.hosted_rooms import HostedOwnerClaim
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def group_host(tmp_path, monkeypatch):
    home = tmp_path / 'state'
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path))
    runner = SimpleNamespace(session_authorities=None)

    def serve(profile):
        path = home if profile == 'default' else home / 'profiles' / profile
        path.mkdir(parents=True)
        return SimpleNamespace(profile_id=str(path), instance_id=profile, events={}, sessions={},
                               runner=runner, persistence=storage_handle(path))

    primary, sibling = serve('default'), serve('writer')
    runner.session_authorities = SessionAuthorities(home)
    runner.session_authorities.add(primary.profile_id, primary)
    runner.session_authorities.add(sibling.profile_id, sibling, name='writer')
    return primary, sibling


def _room(authority, room_id, *, updated_at=1000.0, owner=None):
    return hosted_rooms.create_room(authority.persistence, placement='profile', room_id=room_id,
                                    name=room_id, members=[], authority_gateway_id='gw',
                                    now=updated_at, owner=owner)


def _list_all(authority, *, host_scope=True, **params):
    identity = {'user_id': 'reader', 'capabilities': ['session:read']}
    if host_scope:
        identity['profile_scope'] = 'host'
    connection = AuthorityConnection(authority, object(), identity)
    return asyncio.run(connection.dispatch({'id': 'r', 'method': 'groups.list_all', 'params': params}))


def test_lists_rooms_from_both_served_profiles(group_host):
    primary, sibling = group_host
    _room(primary, 'first')
    _room(sibling, 'second')
    reply = _list_all(primary)
    assert 'result' in reply, reply
    assert [(room['room_id'], room['profile']) for room in reply['result']['rooms']] == [
        ('first', 'default'), ('second', 'writer'),
    ]


def test_profile_bound_socket_cannot_list_the_host(group_host):
    primary, _ = group_host
    reply = _list_all(primary, host_scope=False)
    assert reply.get('error', {}).get('message') == 'permission_denied', reply


def test_listing_does_not_disclose_unclaimed_or_foreign_rooms(group_host):
    primary, sibling = group_host
    epoch = sibling.persistence.runtime.begin_epoch(instance_id=sibling.instance_id)
    subject = principal_subject({'user_id': 'reader'})
    _room(sibling, 'mine', owner=HostedOwnerClaim(epoch=epoch, actor=subject, rule=None))
    _room(sibling, 'foreign', owner=HostedOwnerClaim(epoch=epoch, actor='another-owner', rule=None))
    _room(sibling, 'unclaimed')

    def write_forbidden(*args, **kwargs):
        pytest.fail('listing must not claim ownership')

    sibling.hosted_room_service = SimpleNamespace(authorize_room=write_forbidden)
    reply = _list_all(primary)
    assert [room['room_id'] for room in reply['result']['rooms']] == ['mine']
    assert sibling.persistence.hosted_rooms.owner('unclaimed') is None


def test_keeps_other_profiles_when_one_store_fails(group_host, caplog):
    primary, sibling = group_host
    _room(primary, 'first')

    def unavailable(**kwargs):
        raise StoreUnavailable('store offline')

    sibling.persistence = SimpleNamespace(hosted_rooms=SimpleNamespace(list_rooms=unavailable))
    reply = _list_all(primary)
    assert [room['room_id'] for room in reply['result']['rooms']] == ['first']
    # Named, so a client keeps the rooms it saw there rather than treating them as gone.
    assert reply['result']['unread_profiles'] == ['writer']
    assert any(record.levelname == 'WARNING' and 'writer' in record.message for record in caplog.records)


def test_disbanded_rooms_are_opt_in(group_host):
    primary, sibling = group_host
    room = _room(sibling, 'ended')
    hosted_rooms.disband_room(sibling.persistence, placement='profile', room_id='ended',
                              expected_gateway_id='gw', expected_epoch=room['authority_epoch'], now=2000.0)
    assert _list_all(primary)['result'] == {'rooms': [], 'next_offset': None, 'unread_profiles': []}
    ended, = _list_all(primary, include_disbanded=True)['result']['rooms']
    assert (ended['room_id'], ended['profile'], ended['disbanded_at']) == ('ended', 'writer', 2000.0)


def test_paginates_the_merged_deduplicated_inventory(group_host):
    primary, sibling = group_host
    _room(primary, 'duplicate', updated_at=1000.0)
    _room(sibling, 'duplicate', updated_at=2000.0)
    _room(primary, 'alpha', updated_at=2000.0)
    _room(primary, 'last', updated_at=500.0)
    page = _list_all(primary, limit=2)['result']
    assert [(room['room_id'], room['profile']) for room in page['rooms']] == [
        ('alpha', 'default'), ('duplicate', 'writer'),
    ]
    assert page['next_offset'] == 2
    final = _list_all(primary, limit=1, offset=page['next_offset'])['result']
    assert [room['room_id'] for room in final['rooms']] == ['last']
    assert final['next_offset'] is None


def test_reaches_rows_past_one_full_page_of_a_profile(group_host, monkeypatch):
    """The merge sorts across profiles, so each profile's whole inventory is read, not one page."""
    primary, sibling = group_host
    monkeypatch.setattr(hosted_rooms, 'MAX_ROOM_LIST_LIMIT', 2)
    for index in range(3):
        _room(sibling, f'new-{index}', updated_at=2000.0 + index)
    _room(sibling, 'oldest', updated_at=1000.0)
    _room(primary, 'primary', updated_at=1500.0)

    seen, offset = [], 0
    while offset is not None:
        result = _list_all(primary, offset=offset)['result']
        seen += [room['room_id'] for room in result['rooms']]
        offset = result['next_offset']
    assert seen == ['new-2', 'new-1', 'new-0', 'primary', 'oldest']


def test_single_profile_gateway_labels_its_current_authority(group_host):
    primary, sibling = group_host
    sibling.runner.session_authorities = None
    _room(primary, 'first')
    _room(sibling, 'second')
    room, = _list_all(sibling)['result']['rooms']
    assert (room['room_id'], room['profile']) == ('second', 'writer')


def test_retiring_profile_rooms_are_not_listed(group_host):
    primary, sibling = group_host
    _room(sibling, 'second')
    sibling.retiring = True
    assert _list_all(primary)['result'] == {'rooms': [], 'next_offset': None, 'unread_profiles': []}


# ── One gateway process per profile (host-scoped Desktop connection) ──

@pytest.fixture
def peer_host(tmp_path, monkeypatch):
    """A host with independent profile gateways: default, writer, and an empty profile exist on
    disk, but each gateway process owns only its own authority."""
    home = tmp_path / 'state'
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    (home / 'config.yaml').parent.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text('model:\n  default: m\n')
    for name in ('writer', 'empty'):
        (home / 'profiles' / name).mkdir(parents=True)
        (home / 'profiles' / name / 'config.yaml').write_text('model:\n  default: m\n')
    default_store = storage_handle(home)
    writer_store = storage_handle(home / 'profiles' / 'writer')
    empty_store = storage_handle(home / 'profiles' / 'empty')
    return SimpleNamespace(home=home, default_store=default_store, writer_store=writer_store, empty_store=empty_store)


def _single_profile_gateway(profile_home, instance_id, store):
    from gateway.session_authorities import SessionAuthorities
    runner = SimpleNamespace(session_authorities=SessionAuthorities(profile_home))
    authority = SimpleNamespace(profile_id=str(profile_home), instance_id=instance_id, events={}, sessions={},
                                runner=runner, persistence=store)
    runner.session_authorities.add(profile_home, authority)
    return authority


def _owned_room(store, room_id, subject, *, updated_at=1000.0, instance_id='gw'):
    epoch = store.runtime.begin_epoch(instance_id=instance_id)
    return hosted_rooms.create_room(
        store, placement='profile', room_id=room_id, name=room_id, members=[],
        authority_gateway_id='gw', now=updated_at,
        owner=HostedOwnerClaim(epoch=epoch, actor=subject, rule=None))


def _reader_subject():
    return principal_subject({'user_id': 'reader'})


def test_one_gateway_per_profile_lists_unserved_sibling_profile_rooms(peer_host):
    """Regression for #171768: a single-profile gateway's host-wide read must cover the other
    profiles on the host through their own read-only stores, not report complete coverage of one."""
    subject = _reader_subject()
    _owned_room(peer_host.default_store, 'room-a', subject, updated_at=1000.0)
    _owned_room(peer_host.writer_store, 'room-b', subject, updated_at=2000.0)
    gateway = _single_profile_gateway(peer_host.home, 'default', peer_host.default_store)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [
        ('room-b', 'writer'), ('room-a', 'default'),
    ]
    assert result['unread_profiles'] == []


def test_cold_reload_on_an_empty_profile_gateway_lists_every_profile_store(peer_host):
    """Switching the active agent to an empty profile, or reloading the window with it active, must
    still list each authorized room under its owning profile."""
    subject = _reader_subject()
    _owned_room(peer_host.default_store, 'room-a', subject, updated_at=1000.0)
    _owned_room(peer_host.writer_store, 'room-b', subject, updated_at=2000.0)
    empty_home = peer_host.home / 'profiles' / 'empty'
    gateway = _single_profile_gateway(empty_home, 'empty', peer_host.empty_store)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [
        ('room-b', 'writer'), ('room-a', 'default'),
    ]
    assert result['unread_profiles'] == []


def test_empty_profile_without_a_store_is_covered_not_unread(peer_host):
    subject = _reader_subject()
    _owned_room(peer_host.default_store, 'room-a', subject)
    gateway = _single_profile_gateway(peer_host.home, 'default', peer_host.default_store)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [('room-a', 'default')]
    assert result['unread_profiles'] == []


def test_a_temporarily_unreadable_profile_is_marked_unread(peer_host, monkeypatch, caplog):
    import persistence_assembly

    subject = _reader_subject()
    _owned_room(peer_host.default_store, 'room-a', subject)
    _owned_room(peer_host.writer_store, 'room-b', subject)
    writer_home = (peer_host.home / 'profiles' / 'writer').resolve()

    def unavailable(target, **_kwargs):
        if Path(target).resolve() == writer_home:
            raise StoreUnavailable('store offline')
        raise AssertionError(f'unexpected reader target {target}')

    monkeypatch.setattr(persistence_assembly, 'open_persistence_reader', unavailable)
    gateway = _single_profile_gateway(peer_host.home, 'default', peer_host.default_store)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [('room-a', 'default')]
    assert result['unread_profiles'] == ['writer']
    assert any(record.levelname == 'WARNING' and 'writer' in record.message for record in caplog.records)


def test_a_genuinely_disbanded_peer_room_is_removed(peer_host):
    subject = _reader_subject()
    _owned_room(peer_host.default_store, 'room-a', subject, updated_at=1000.0)
    room_b = _owned_room(peer_host.writer_store, 'room-b', subject, updated_at=2000.0)
    gateway = _single_profile_gateway(peer_host.home, 'default', peer_host.default_store)
    assert [room['room_id'] for room in _list_all(gateway)['result']['rooms']] == ['room-b', 'room-a']

    hosted_rooms.disband_room(peer_host.writer_store, placement='profile', room_id='room-b',
                              expected_gateway_id='gw', expected_epoch=room_b['authority_epoch'], now=3000.0)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [('room-a', 'default')]
    assert result['unread_profiles'] == []


def test_peer_profile_reader_applies_owner_filtering(peer_host):
    subject = _reader_subject()
    _owned_room(peer_host.writer_store, 'mine', subject)
    _owned_room(peer_host.writer_store, 'foreign', 'another-owner', instance_id='gw')
    hosted_rooms.create_room(peer_host.writer_store, placement='profile', room_id='unclaimed', name='unclaimed',
                             members=[], authority_gateway_id='gw')
    gateway = _single_profile_gateway(peer_host.home, 'default', peer_host.default_store)
    result = _list_all(gateway)['result']
    assert [(room['room_id'], room['profile']) for room in result['rooms']] == [('mine', 'writer')]
    assert result['unread_profiles'] == []
