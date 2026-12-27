def last_n_items(items, n):
    """Return the last n items of the list, in order."""
    if n <= 0:
        return []
    result = []
    for i in range(len(items) - n + 1, len(items)):
        result.append(items[i])
    return result
