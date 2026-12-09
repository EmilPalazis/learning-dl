from value import Value

# inputs x1, x2
x1 = Value(2.0)
x2 = Value(0.0)

# weights w1, w2
w1 = Value(-3.0)
w2 = Value(1.0)

# bias
bias = Value(8.0)

# x1*w1 + x2*w2 + bias
x1w1 = x1 * w1
x2w2 = x2 * w2
act = x1w1 + x2w2 + bias

# tanh χτισμένο από exp, + και /
e = (2 * act).exp()
o = (e - 1) / (e + 1)

o.backward()

print(act.data, o.data)
print(act.grad, x1.grad, w1.grad, x2.grad, w2.grad, bias.grad)