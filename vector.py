class Vector:
    def __init__(self, L):
        self.L = L

    def __repr__(self):
        return "Vector({})".format(self.L)

    def __add__(self, other):
        return Vector([x + y for x, y in zip(self.L, other.L)])

    def __mul__(self, other):
        return Vector([x * y for x, y in zip(self.L, other.L)])


if __name__ == "__main__":
    a = Vector([1, 2, 3])
    b = Vector([4, 5, 6])
    print(a + b)  # Vector([5, 7, 9])
    print(a * b)  # Vector([4, 10, 18])