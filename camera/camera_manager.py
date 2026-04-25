# Attaches a third-person follow camera per ego vehicle and pushes BGR frames
# into the shared frame_queue for the dashboard.

import numpy as np
import carla

CAM_WIDTH = 480
CAM_HEIGHT = 270
CAM_FOV = "100"

CAMERA_TRANSFORM = carla.Transform(
    carla.Location(x=-6.0, z=3.0),
    carla.Rotation(pitch=-15.0),
)


def _make_callback(agent_id, frame_queue):
    def _callback(image):
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))
            bgr = arr[:, :, :3].copy()
            try:
                frame_queue.put_nowait({"agent_id": agent_id, "frame": bgr})
            except Exception:
                pass
        except Exception as e:
            print(f"[camera_manager] callback agent {agent_id} failed: {e}")
    return _callback


def attach_third_person_camera(world, ego, agent_id, frame_queue):
    blueprint_library = world.get_blueprint_library()
    cam_bp = blueprint_library.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(CAM_WIDTH))
    cam_bp.set_attribute("image_size_y", str(CAM_HEIGHT))
    cam_bp.set_attribute("fov", CAM_FOV)

    try:
        camera = world.spawn_actor(cam_bp, CAMERA_TRANSFORM, attach_to=ego)
    except Exception as e:
        raise RuntimeError(f"could not spawn camera on agent {agent_id}: {e}")

    camera.listen(_make_callback(agent_id, frame_queue))
    return camera


def attach_collision_sensor(world, ego, state):
    blueprint_library = world.get_blueprint_library()
    bp = blueprint_library.find("sensor.other.collision")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.listen(lambda event: state.update({"collision": True}))
    return sensor


def attach_lane_invasion_sensor(world, ego, state):
    blueprint_library = world.get_blueprint_library()
    bp = blueprint_library.find("sensor.other.lane_invasion")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.listen(lambda event: state.update({"lane_invasion": True}))
    return sensor


def attach_obstacle_sensor(world, ego, state, distance=50.0):
    blueprint_library = world.get_blueprint_library()
    bp = blueprint_library.find("sensor.other.obstacle")
    bp.set_attribute("distance", str(distance))
    bp.set_attribute("hit_radius", "1.0")
    bp.set_attribute("only_dynamics", "False")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.listen(lambda event: state.update({"nearest_obstacle_distance": event.distance}))
    return sensor


def attach_all_sensors(world, ego, agent_id, frame_queue):
    state = {
        "collision": False,
        "lane_invasion": False,
        "nearest_obstacle_distance": 50.0,
    }
    sensors = {
        "camera": attach_third_person_camera(world, ego, agent_id, frame_queue),
        "collision": attach_collision_sensor(world, ego, state),
        "lane_invasion": attach_lane_invasion_sensor(world, ego, state),
        "obstacle": attach_obstacle_sensor(world, ego, state),
    }
    return sensors, state


def destroy_sensors(sensors):
    for s in sensors.values():
        try:
            s.stop()
        except Exception:
            pass
        try:
            s.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    import time
    import os
    import cv2
    from multiprocessing import Queue
    import sim.carla_env as ce
    from agents.ego_agent import spawn_ego_vehicle

    frame_queue = Queue(maxsize=100)
    actors = []
    try:
        client = ce.connect(retries=1, timeout=3.0)
        world = ce.load_town(client)
        spawn_point = ce.get_spawn_point(world, 0)
        ego = spawn_ego_vehicle(world, spawn_point)
        actors.append(ego)
        sensors, state = attach_all_sensors(world, ego, agent_id=1, frame_queue=frame_queue)
        actors.extend(sensors.values())
        time.sleep(2.0)

        if not frame_queue.empty():
            item = frame_queue.get()
            out_path = os.path.abspath("test.jpg")
            cv2.imwrite(out_path, item["frame"])
            print(f"saved {out_path} ({item['frame'].shape})")
        else:
            print("no frames received in 2s")
    except Exception as e:
        print(f"CARLA test skipped: {e}")
    finally:
        ce.destroy_actors(client if 'client' in dir() else None, actors)
