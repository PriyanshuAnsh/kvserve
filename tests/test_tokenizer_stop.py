from kvserve.tokenizer import StopStringFilter


def feed(f: StopStringFilter, deltas: list[str]) -> tuple[str, bool]:
    out, stopped = "", False
    for d in deltas:
        emit, stopped = f.push(d)
        out += emit
        if stopped:
            return out, True
    return out + f.flush(), False


def test_no_stops_passes_text_through():
    assert feed(StopStringFilter([]), ["ab", "cd"]) == ("abcd", False)


def test_stop_split_across_deltas_is_excluded():
    assert feed(StopStringFilter(["END"]), ["hello E", "N", "D more"]) == ("hello ", True)


def test_partial_stop_prefix_is_released_when_it_does_not_complete():
    assert feed(StopStringFilter(["END"]), ["EN", "x"]) == ("ENx", False)


def test_earliest_of_several_stops_wins():
    assert feed(StopStringFilter(["\n\n", "STOP"]), ["a STOP b\n\n"]) == ("a ", True)
