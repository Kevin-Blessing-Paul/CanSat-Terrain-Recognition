from camera import capture

from terrain_classifier import classify

from seed_logic import choose_seed

from servo_control import release

released = False

while True:

    frame = capture()

    terrain, confidence = classify(frame)

    print(
        terrain,
        confidence
    )

    if (
        confidence > 0.85
        and not released
    ):

        seed = choose_seed(
            terrain
        )

        if seed:

            release(seed)

            released = True