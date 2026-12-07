def f(x):
    return 3*x**2 - 4*x + 5

x = 3
h = 1e-13

numerical = (f(x + h) - f(x)) / h   # (f(x + h) - f(x)) / h
#print(numerical)

a = 2.0
b = -3.0
c = 10.0

def d(a, b, c):
    return a*b + c

h = 0.0001
base = d(a, b, c)

da = (d(a+h,b,c) - base) / h  # κούνησε μόνο το a κατά h
db = (d(a,b+h,c) - base) / h   # κούνησε μόνο το b κατά h
dc = (d(a,b,c+h) - base) / h   # κούνησε μόνο το c κατά h

print(base, da, db, dc)
