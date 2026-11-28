from analysis.repetitions import RepetitionCounter


def test_counter(angles, expected):
    counter = RepetitionCounter()

    for angle in angles:
        counter.update(angle)

    assert counter.count == expected, (
        f"Ожидалось: {expected}, "
        f"получено: {counter.count}"
    )

    print(f"PASS: {angles} -> {counter.count}")


test_counter([175, 175, 175], 0)

test_counter([175, 175, 175, 80, 175, 175, 175], 0)

test_counter([175, 85, 85, 85, 175, 175, 175], 1)

test_counter([175, 120, 120, 120, 175], 0)

test_counter([85, 85, 85, 175, 175, 175] * 2, 2)

test_counter([float("nan"), None, 175], 0)

print("Все тесты успешно пройдены!")
