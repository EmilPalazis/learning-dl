import math

class Value:

    def __init__(self,data,_children=(),_op=''):
        self.data = data
        self.grad = 0.0 
        self._backward = lambda : None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data + other.data, (self,other),'+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        
        out._backward = _backward
        
        return out
    
    
    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other) 
        out = Value(self.data * other.data,(self,other),'*')
        
        def _backward():
            self.grad += other.data * out.grad 
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self,other):
        assert isinstance(other,(int,float))
        out = Value(self.data ** other,(self,), f'** {other}')

        def _backward():
            self.grad += other*self.data**(other-1) * out.grad
        out._backward = _backward

        return out

    def __rmul__(self, other):      ### checks if b*a exists by __mul__ in a*b case when a is integer and not a type Value
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __neg__(self):
        return self *-1

    def __sub__(self, other):
        return self +(-other)

    def tanh(self):
        x = self.data
        t = (math.exp(2*x)-1)/(math.exp(2*x)+1)
        out = Value(t,(self, ),'tanh')

        def _backward():
            self.grad += (1-t**2) * out.grad   
        
        out._backward = _backward
        return out
    
    def exp(self):
        x = self.data
        out = Value(math.exp(x),(self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward

        return out
    
    def backward(self):
        ### topological Sort ### ensures that we are not calling a node last in the graph before we call a node aerlier in the graph

        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()



a = Value(2.0)
b = Value(4.0,)
e= a-b
c = Value(10.0,)
d = a*b + c; 
print(e)

#inputs x1,x2
x1 = Value(2.0)
x2 = Value(0.0)

#weights w1,w2
w1 = Value(-3.0)
w2 = Value(1.0)

#bias
b = Value(8.0)

#x1*w1+x2*w2
x1w1 = x1*w1
x2w2 = x2*w2
x1w1x2w2 = x1w1 + x2w2
n = x1w1x2w2 + b
#---o = n.tanh()
e = (2*n).exp()
o = (e-1) / (e+1)
#---
o.backward()
#print(n.data, o.data)
#print(n.grad, x1.grad, w1.grad, x2.grad, w2.grad, b.grad)
