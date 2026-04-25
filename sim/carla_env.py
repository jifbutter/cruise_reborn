# Wraps CARLA client connection, Town05 world load, weather + NPC spawning.
# Shared by all 5 worker processes via port 2000.

import random
import time
import carla

CARLA_HOST = "localhost"
CARLA_PORT = 2000
CARLA_TIMEOUT = 60.0
TARGET_MAP = "Town05"

WEATHER_MAP = {
    "clear":      carla.WeatherParameters.ClearNoon,
    "rain":       carla.WeatherParameters.HardRainNoon,
    "fog":        carla.WeatherParameters.SoftRainNight,
    "night":      carla.WeatherParameters.ClearNight,
    "heavy_rain": carla.WeatherParameters.HardRainSunset,
}


def connect(host=CARLA_HOST, port=CARLA_PORT, timeout=CARLA_TIMEOUT, retries=3):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            _ = client.get_server_version()
            return client
        except Exception as e:
            last_err = e
            print(f"[carla_env] connect attempt {attempt} failed: {e}")
            time.sleep(2.0)
    raise RuntimeError(f"could not connect to CARLA at {host}:{port}: {last_err}")


def load_town(client, map_name=TARGET_MAP):
    try:
        world = client.get_world()
        current = world.get_map().name
        if map_name not in current:
            print(f"[carla_env] loading {map_name} (current: {current})")
            world = client.load_world(map_name)
            time.sleep(2.0)
        return world
    except Exception as e:
        raise RuntimeError(f"failed to load map {map_name}: {e}")


def set_weather(world, weather_key):
    try:
        params = WEATHER_MAP.get(weather_key, carla.WeatherParameters.ClearNoon)
        world.set_weather(params)
    except Exception as e:
        print(f"[carla_env] set_weather({weather_key}) failed: {e}")


def get_spawn_point(world, index):
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("no spawn points available in current map")
    return spawn_points[index % len(spawn_points)]


def spawn_npc_vehicles(client, world, count, exclude_locations=None, tm_port=8000):
    exclude_locations = exclude_locations or []
    blueprint_library = world.get_blueprint_library()
    vehicle_bps = [bp for bp in blueprint_library.filter("vehicle.*")
                   if int(bp.get_attribute("number_of_wheels")) == 4]
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)

    spawned = []
    try:
        tm = client.get_trafficmanager(tm_port)
        tm.set_synchronous_mode(False)
    except Exception as e:
        print(f"[carla_env] traffic manager unavailable: {e}")
        tm = None

    for sp in spawn_points:
        if len(spawned) >= count:
            break
        too_close = any(sp.location.distance(loc) < 6.0 for loc in exclude_locations)
        if too_close:
            continue
        bp = random.choice(vehicle_bps)
        try:
            actor = world.try_spawn_actor(bp, sp)
            if actor is None:
                continue
            actor.set_autopilot(True, tm_port if tm else 8000)
            spawned.append(actor)
        except Exception as e:
            print(f"[carla_env] vehicle spawn skipped: {e}")
            continue
    return spawned


def spawn_npc_pedestrians(client, world, count):
    if count <= 0:
        return [], []
    blueprint_library = world.get_blueprint_library()
    walker_bps = blueprint_library.filter("walker.pedestrian.*")
    controller_bp = blueprint_library.find("controller.ai.walker")

    walkers = []
    controllers = []
    attempts = 0
    while len(walkers) < count and attempts < count * 5:
        attempts += 1
        spawn_loc = world.get_random_location_from_navigation()
        if spawn_loc is None:
            continue
        transform = carla.Transform(spawn_loc)
        bp = random.choice(walker_bps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        try:
            walker = world.try_spawn_actor(bp, transform)
            if walker is None:
                continue
            controller = world.try_spawn_actor(controller_bp, carla.Transform(), walker)
            if controller is None:
                walker.destroy()
                continue
            walkers.append(walker)
            controllers.append(controller)
        except Exception as e:
            print(f"[carla_env] pedestrian spawn skipped: {e}")
            continue

    try:
        if world.get_settings().synchronous_mode:
            world.tick()
        else:
            world.wait_for_tick(seconds=2.0)
    except Exception as e:
        print(f"[carla_env] world tick after pedestrian spawn failed: {e}")
    for c in controllers:
        try:
            c.start()
            target = world.get_random_location_from_navigation()
            if target is not None:
                c.go_to_location(target)
            c.set_max_speed(1.4)
        except Exception as e:
            print(f"[carla_env] pedestrian controller start failed: {e}")
    return walkers, controllers


def destroy_actors(client, actors):
    for actor in actors:
        try:
            actor.destroy()
        except Exception:
            pass


def apply_scenario(client, world, scenario, spawn_exclude=None):
    set_weather(world, scenario.get("weather", "clear"))
    npc_vehicles = spawn_npc_vehicles(
        client, world,
        scenario.get("num_vehicles", 0),
        exclude_locations=spawn_exclude or [],
    )
    walkers, controllers = spawn_npc_pedestrians(
        client, world,
        scenario.get("num_pedestrians", 0),
    )
    return {
        "vehicles": npc_vehicles,
        "walkers": walkers,
        "walker_controllers": controllers,
    }


if __name__ == "__main__":
    client = connect()
    world = load_town(client)
    print(f"connected; map={world.get_map().name}; "
          f"spawn_points={len(world.get_map().get_spawn_points())}")
    set_weather(world, "rain")
    print("weather set to rain")
    npcs = spawn_npc_vehicles(client, world, 3)
    print(f"spawned {len(npcs)} test vehicles")
    time.sleep(2.0)
    destroy_actors(client, npcs)
    print("destroyed test vehicles; OK")
