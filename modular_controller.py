from skill_composer import PickPlaceComposer


def solve(robot, task=None):
    composer = PickPlaceComposer()
    return composer.solve(robot, task=task)