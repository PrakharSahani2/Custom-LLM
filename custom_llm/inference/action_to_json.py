import re

def actions_to_json(action_text: str):
    """
    Converts model output like:
    ACTION_INPUT FIELD_name VALUE_Ramesh ACTION_INPUT FIELD_phone VALUE_9876543210
    into:
    {"name": "Ramesh", "phone": "9876543210"}
    """

    result = {}

    # split by ACTION_
    parts = action_text.split("ACTION_")

    for p in parts:
        p = p.strip()
        if not p:
            continue

        # INPUT case
        match = re.search(r"FIELD_(\w+)\s+VALUE_(.+)", p)

        if match:
            field = match.group(1)
            value = match.group(2)

            # clean commas if list
            if "," in value:
                value = [v.strip() for v in value.split(",")]

            result[field] = value

    return result
