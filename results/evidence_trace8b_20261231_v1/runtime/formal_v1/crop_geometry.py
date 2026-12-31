"""Map normalized view coordinates to an integer crop on the original image."""


def unit_bbox(values):
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError("bbox_2d must have four coordinates")
    if any(type(value) not in (int, float) for value in values):
        raise ValueError("bbox_2d coordinates must be numbers")
    left, top, right, bottom = values
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("bbox_2d must be ordered and within [0,1]")
    return left, top, right, bottom


def _fit_axis(start, end, size, min_px):
    minimum = min(size, min_px)
    if end - start < minimum:
        start = min(max(0, (start + end - minimum) / 2), size - minimum)
        end = start + minimum
    # Round the endpoints independently, with a floor on the integer width.
    first = round(start)
    last = min(size, max(first + minimum, round(end)))
    return first, last


def executed_box(values, source_box, image_size, min_px):
    left, top, right, bottom = unit_bbox(values)
    x0, y0, x1, y1 = source_box
    width, height = x1 - x0, y1 - y0
    x_start, x_end = _fit_axis(x0 + left * width, x0 + right * width, image_size[0], min_px)
    y_start, y_end = _fit_axis(y0 + top * height, y0 + bottom * height, image_size[1], min_px)
    return x_start, y_start, x_end, y_end
