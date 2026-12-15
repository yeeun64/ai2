"""Select source-coordinate proposal bands without inspecting any artwork features."""

from itertools import combinations


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, right-left) * max(0, bottom-top)
    a_area = (a[2]-a[0]) * (a[3]-a[1])
    b_area = (b[2]-b[0]) * (b[3]-b[1])
    return overlap / (a_area+b_area-overlap)


def select_band(photo, settings):
    candidates = []
    ranked = sorted(enumerate(photo["boxes"], 1), key=lambda item: (-item[1]["detector_score"], item[0]))
    for ordinal, proposal in ranked:
        box = proposal["box_xyxy"]
        x0, y0, x1, y1 = box
        if not 0 <= x0 < x1 <= photo["width"] or not 0 <= y0 < y1 <= photo["height"]:
            raise ValueError(f"Invalid proposal box for photo {photo['photo_id']}")
        if min(x1-x0, y1-y0) < settings["minimum_side_pixels"]:
            continue
        if any(iou(box, kept["box"]) > settings["duplicate_iou"] for kept in candidates):
            continue
        candidates.append({"proposal_number": ordinal, "box": box})
    candidates.sort(key=lambda item: ((item["box"][0]+item["box"][2])/2, item["proposal_number"]))
    minimum = settings["minimum_proposals"]
    for count in range(len(candidates), minimum-1,-1):
        winners = []
        for group in combinations(candidates, count):
            boxes = [entry["box"] for entry in group]
            low, high = max(b[1] for b in boxes), min(b[3] for b in boxes)
            fraction = (high-low)/min(b[3]-b[1] for b in boxes)
            if fraction < settings["minimum_common_vertical_fraction"]:
                continue
            if any(b[0]-a[2] < -settings["maximum_horizontal_overlap_fraction"]*min(a[2]-a[0],b[2]-b[0])
                   for a,b in zip(boxes,boxes[1:])):
                continue
            selected = {entry["proposal_number"] for entry in group}
            # Preserve proposed instances in the intervening part of the same visible band.
            if any(boxes[0][0] < (b[0]+b[2])/2 < boxes[-1][2] and b[1] < high and b[3] > low
                   for entry in candidates if entry["proposal_number"] not in selected
                   for b in [entry["box"]]):
                continue
            winners.append((float(fraction), tuple(-entry["proposal_number"] for entry in group), group))
        if winners:
            return list(max(winners)[2])
    return []
