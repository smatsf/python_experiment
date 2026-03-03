class Test:
    def __init__(self,x):
        self.x = x
    
    #a=Test(10)
    b = Test(10)
    #print(a == b,a is b)
    n=[2,4]
    m=map(lambda x: x+1,n)
    print(list(m))
    print(sum(m))