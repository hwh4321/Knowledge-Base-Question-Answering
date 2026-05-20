# Python 高级特性

## 装饰器 (Decorator)

装饰器是 Python 中一种强大的设计模式, 用于在不修改原函数的情况下增加额外功能。

```python
def log_call(func):
    def wrapper(*args, **kwargs):
        print(f"调用函数: {func.__name__}")
        result = func(*args, **kwargs)
        print(f"函数 {func.__name__} 执行完成")
        return result
    return wrapper

@log_call
def add(a, b):
    return a + b

# 输出: 调用函数: add
#       函数 add 执行完成
#       result = 3
```

装饰器的本质是一个接受函数作为参数并返回新函数的高阶函数。`@` 语法糖等价于 `add = log_call(add)`。

## 生成器 (Generator)

生成器是一种特殊的迭代器, 使用 `yield` 关键字逐个产生值, 而不是一次性计算并返回全部结果。

```python
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

# 生成斐波那契数列前 10 个数
for num in fibonacci(10):
    print(num)
```

生成器的核心优势:
- 惰性计算: 只在需要时才计算下一个值
- 内存友好: 不需要一次性存储所有结果
- 无限序列: 可以表示无穷的数据流

## 上下文管理器 (Context Manager)

上下文管理器用于管理资源, 确保资源在使用后被正确释放。

```python
class FileManager:
    def __init__(self, filename, mode):
        self.filename = filename
        self.mode = mode
    
    def __enter__(self):
        self.file = open(self.filename, self.mode)
        return self.file
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()

# 使用自定义上下文管理器
with FileManager('test.txt', 'w') as f:
    f.write('Hello, World!')
```

`with` 语句的作用:
1. 进入时调用 `__enter__` 方法
2. 退出时调用 `__exit__` 方法 (无论是否有异常)
3. 确保即使发生异常, 资源也会被正确清理

## 元类 (Metaclass)

元类是创建类的类。Python 中默认的元类是 `type`。

```python
# 使用 type 动态创建类
MyClass = type('MyClass', (object,), {'x': 10, 'greet': lambda self: 'Hello'})
```

元类的主要用途:
- 控制类的创建过程
- 自动注册子类
- 实现单例模式
- API 验证和接口检查
