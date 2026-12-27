def add_tag(tag, tags=[]):
    """Return a new list with tag appended to tags."""
    tags.append(tag)
    return tags


def build_report(user_tags):
    base = add_tag("report")
    return base + user_tags
