"""One visibility policy shared by the v5.1 evaluation adapter and data converter."""

from copy import copy


def visible(initial, total, mode):
    if initial < 1 or initial > total or mode not in ("full", "latest"):
        raise ValueError((initial, total, mode))
    if mode == "full" or total <= initial + 1:
        return tuple(range(total))
    return (*range(initial), total - 1)


def project(st, mode):
    """Never mutate the tool's image/geometry registry or the recorded trajectory."""
    initial = len(st.case["images"])
    if len(st.images) != initial + st.env.crops:
        raise ValueError("only use on committed caption observations")
    keep = visible(initial, len(st.images), mode)
    req = copy(st)
    req.images = [st.images[i] for i in keep]
    messages = []
    index = 0
    for msg in st.msgs:
        if isinstance(msg["content"], str):
            messages.append(msg)
            continue
        content = []
        for part in msg["content"]:
            if part["type"] == "image":
                index += 1
                if index - 1 not in keep:
                    continue
            content.append(part)
        messages.append(dict(msg, content=content))
    if index != len(st.images):
        raise ValueError("image/placeholder mismatch")
    req.msgs = messages
    return req, keep


def five_crop_system(s):
    if s.count("At most eight crops") != 1:
        raise ValueError("unexpected SFT system prompt")
    return s.replace("At most eight crops", "At most five crops")


def project_sft(row, mode="latest"):
    """Archive examples have exactly one task image and one crop per tool receipt."""
    keep = visible(1, len(row["images"]), mode)
    messages = []
    index = 0
    for j, msg in enumerate(row["conversations"]):
        text = msg["value"]
        # v5.1 finish_turn strips outer whitespace on past parsed messages.
        # Leave the archived supervised reply byte for byte intact.
        if msg["from"] == "gpt" and j + 1 < len(row["conversations"]):
            text = text.strip()
        if msg["from"] == "system":
            text = five_crop_system(text)
        if "<image>" in text:
            if msg["from"] != "human" or text.count("<image>") != 1:
                raise ValueError(row["id"])
            if index not in keep:
                text = text.replace("<image>", "")
            index += 1
        messages.append(dict(msg, value=text))
    if index != len(row["images"]):
        raise ValueError(row["id"])
    return dict(row, conversations=messages, images=[row["images"][i] for i in keep])
