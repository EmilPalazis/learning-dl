
class Vector:

    def __init__(self,L):
        self.L = L
    def __repr__(self):
        return "Vector({})".format(self.L)
    def __add__(self, other):
        return Vector([x+y for x,y in zip(self.L,other.L)])

print(Vector([1, 2, 3]) + Vector([4, 5, 6]))
