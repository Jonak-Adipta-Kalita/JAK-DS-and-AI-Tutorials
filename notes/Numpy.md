# NumPy
- "*Python Library for fast **N-Dimensional Arrays** and the Math on them*"
- `{python}import numpy as np`

## Why not Lists?
- Array holds *one* dtype, stored compactly -> **much faster**, less memory
- Math works *element-wise*, no loops (**Vectorization**)

## Array Basics
```python
arr = np.array([[1, 2, "3"], [4, 5, 6], ["7", 8, 9]], dtype=np.int32)  # strings get converted
arr.shape     # (3, 3)
arr.ndim      # 2 -> no. of axes
arr.size      # 9 -> total elements
arr.dtype     # int32
arr.astype(np.float64)   # copy with another dtype
arr.tolist()             # back to a List
```
- **dtypes**: `int8/16/32/64`, `uint8` (images, 0-255), `float32/64`, `bool`, `str_`, `object`
- **\*** Integer arrays *cut off* decimals on assignment, and small types *overflow* silently

## Creating Arrays
```python
shape = (2, 5, 3)
np.zeros(shape); np.ones(shape); np.full(shape, 9)
np.empty(shape)            # only allocates, values are GARBAGE
np.zeros_like(arr)         # same shape and dtype as arr
np.eye(3)                  # Identity Matrix
np.diag([1, 2, 3])         # Diagonal Matrix
np.arange(0, 100, 5)       # step of 5, stop NOT included
np.linspace(0, 100, 5)     # 5 points, stop included
```

## Random
```python
rng = np.random.default_rng(42)    # seed -> same numbers every run
rng.integers(0, 100, size=(2, 3))  # high NOT included
rng.random((2, 3))                 # uniform [0, 1)
rng.normal(0, 1, size=5)           # mean, std
rng.choice([10, 20, 30], size=4, replace=True)
rng.permutation(10)                # shuffled 0..9
```
- Older way: `np.random.randint`, `np.random.choice`, `np.random.seed`

## Indexing & Slicing
```python
a = np.arange(1, 13).reshape(3, 4)
a[0, 2]        # row 0, col 2
a[1]           # 2nd row
a[:, 1]        # all rows of column 1
a[0:2, 1:3]    # sub-matrix
a[-1]          # last row
a[::2]         # every 2nd row
```
- **Boolean Masking**:
```python
a[a > 5]                        # 1D array of matches
a[(a > 2) & (a % 2 == 0)]       # use & | ~ with brackets, not and/or/not
np.where(a > 5, a, 0)           # if-else, element-wise
np.clip(a, 3, 8)                # limit values to [3, 8]
```
- **Fancy Indexing**: `{python}a[[0, 2]]` -> rows 0 and 2

## Iterating
- **\*** Prefer Vectorization, Python loops over arrays are *slow*
```python
a = np.array([[1, 2], [3, 4]])
for row in a: print(row)                      # goes over the 1st axis (rows)
for x in a.flat: print(x)                     # every element
for x in np.nditer(a): print(x)               # every element, any no. of dims
for idx, x in np.ndenumerate(a): print(idx, x)  # with index
```
- Changing the loop variable does *not* change the array, use indexing or `nditer` with `readwrite`
```python
with np.nditer(a, op_flags=["readwrite"]) as it:
    for x in it: x[...] = x * 10
a
```

## Masked Arrays (numpy.ma)
- "*An array + a **mask** that hides invalid values, without deleting them*"
- **\*** In the mask, `True` means **hidden**
```python
import numpy.ma as ma
d = ma.masked_array([10, 20, -999, 40], mask=[0, 0, 1, 0])
d                    # [10 20 -- 40]
d.mean()             # ignores the hidden value
d.count()            # 3 -> no. of valid values
d.data               # original values
d.mask               # the mask
d.compressed()       # only valid values, as 1D array
d.filled(0)          # hidden values replaced by 0
```
- **Making masks**:
```python
raw = np.array([10, 20, -999, 40])
ma.masked_equal(raw, -999)
ma.masked_where(raw < 0, raw)
ma.masked_greater(raw, 30)
ma.masked_invalid([1.0, np.nan, np.inf])   # hides NaN and inf
```
- **Changing the mask**:
```python
d[0] = ma.masked     # hide
d[2] = 30            # assigning a value unhides (soft mask)
d
```
- **Boolean Mask vs numpy.ma**: Boolean Mask *picks out* values (loses the 2D shape), `ma` *keeps the shape* and skips them in the math

## Views vs Copies
- **\*** A *slice* is a **View**, changing it changes the original
- Boolean and Fancy Indexing give a **Copy**
```python
a = np.arange(5)
v = a[1:3]; v[0] = 99          # a changes
c = a[1:3].copy(); c[0] = 0    # a is safe
np.shares_memory(a, v)         # True
```
- `.flatten()` -> always a Copy
- `.ravel()` -> a View *when possible*

## Reshaping
```python
a = np.arange(12)
a.reshape(3, 4)       # product of shape must equal size
a.reshape(-1, 2)      # -1 -> figure it out
a.reshape(3, 4).T     # Transpose, or .transpose()
a[:, np.newaxis]      # shape (12, 1)
np.expand_dims(a, 0)  # shape (1, 12)
np.squeeze(np.ones((1, 3, 1)))   # shape (3,)
```
- `.resize()` changes the array *itself* and returns nothing

## Math (ufuncs)
- Work on the *whole array*
```python
x = np.array([1.0, 4.0, 9.0])
x + 2; x * x; x ** 2          # np.power(x, 2) is the same
np.sqrt(x); np.exp(x); np.log(x); np.log10(x)
np.abs(-x); np.sin(x); np.round(x / 7, 2)
np.floor(x / 2); np.ceil(x / 2)
np.maximum(x, 3)              # element-wise, NOT the same as max
```

## Vectorization
- "*Applying an operation to the **whole array** at once, without writing a loop*"

### np.vectorize (your own functions on arrays)
- A normal function with `if` works on **one value**, `{python}square_if_even(arr)` gives an *Error*
- `np.vectorize` wraps it, so it runs on **every element**
```python
def square_if_even(x):
    if x % 2 == 0:
        return x ** 2
    else:
        return x

arr = np.array([1, 2, 3, 4, 5, 6])
vectorized_square_if_even = np.vectorize(square_if_even)
print(vectorized_square_if_even(arr))     # [ 1  4  3 16  5 36]
```
- Works on *any shape*, output has the same shape
```python
vectorized_square_if_even(arr.reshape(2, 3))
```
- **Many Arguments** -> they get *Broadcast*
```python
def bigger(a, b):
    return a if a > b else b

np.vectorize(bigger)(arr, 3)              # [3 3 3 4 5 6]
```
- **As a Decorator**:
```python
@np.vectorize
def grade(m):
    return "pass" if m >= 40 else "fail"

grade(np.array([35, 80, 55]))
```
- **\*** Output dtype is guessed from the **first** result, set `otypes` if types can differ
```python
quarter_if_even = lambda x: x / 4 if x % 2 == 0 else x
np.vectorize(quarter_if_even)(arr)                   # [1 0 3 1 5 1], decimals LOST
np.vectorize(quarter_if_even, otypes=[float])(arr)   # [1. 0.5 3. 1. 5. 1.5]
```
- **\*** It is for *convenience*, inside it is still a Python loop

### Built-in Vectorization (the fast one)
- Same result as above, but the loop runs in compiled C
```python
np.where(arr % 2 == 0, arr ** 2, arr)
np.select([arr > 4, arr > 2], [100, 10], default=0)   # many conditions
```
```python
import time
x = np.arange(1_000_000)

start = time.perf_counter()
r1 = vectorized_square_if_even(x)
print("np.vectorize:", time.perf_counter() - start)

start = time.perf_counter()
r2 = np.where(x % 2 == 0, x ** 2, x)
print("np.where:", time.perf_counter() - start)
```

## Broadcasting
- "*Stretching smaller arrays so that shapes match*"
- Compare shapes from the **right** -> each pair must be *equal* or one of them `1`
```python
m = np.ones((3, 4))
m + 5                          # scalar
m + np.arange(4)               # (4,)  -> added to every row
m + np.arange(3).reshape(3, 1) # (3,1) -> added to every column
```
- `m + np.arange(3)` -> *Error*, coz 4 and 3 don't match
- **\*** `(m,)` minus `(m,1)` silently gives `(m,m)`, a common ML bug

## Aggregate Functions
```python
a = np.array([[1, 2, 3], [4, 5, 6]])
a.sum()             # 21
a.sum(axis=0)       # [5 7 9] -> down the rows, one per column
a.sum(axis=1)       # [6 15]  -> across the columns, one per row
a.min(); a.max(); a.mean(); a.std(); a.var()
np.median(a); np.percentile(a, 75)
a.argmin(); a.argmax()          # index in the flattened array
a.cumsum(); a.prod()
a.mean(axis=0, keepdims=True)   # shape (1, 3)
(a > 2).sum(); np.any(a > 5); np.all(a > 0)
```
- **\*** The `axis` you give is the one that *disappears*
- `std()` divides by $N$, use `ddof=1` for Sample Std

## Sorting & Searching
```python
x = np.array([3, 1, 2, 3])
np.sort(x)                # copy, x.sort() sorts in place
np.argsort(x)             # indices that would sort it
np.sort(x)[::-1]          # descending
np.unique(x, return_counts=True)
np.nonzero(x > 2)         # indices where True
np.isin(x, [1, 2])
np.intersect1d(x, [2, 5]); np.union1d(x, [2, 5]); np.setdiff1d(x, [2, 5])
```

## Special Values
```python
np.isnan(np.nan); np.isinf(np.inf)
np.nan == np.nan                 # False! always use isnan
x = np.array([1, np.nan, 3])
np.nanmean(x); np.nansum(x)      # ignore NaN
np.nan_to_num(x, nan=0.0)
```

## Merging Arrays
```python
a1 = np.array([[1, 2, 3], [4, 5, 6]])
a2 = a1 + 6
np.concatenate((a1, a2), axis=0)   # add rows, same as vstack
np.concatenate((a1, a2), axis=1)   # add columns, same as hstack
np.stack((a1, a2))                 # NEW axis -> (2, 2, 3)
np.column_stack(([1, 2], [3, 4]))  # 1D arrays as columns
```

## Splitting Arrays
```python
np.split(a1, 3, axis=1)        # must divide equally
np.array_split(a1, 2, axis=1)  # unequal is fine
np.vsplit(a1, 2); np.hsplit(a1, 3)
```

## Add / Remove Elements
- All return a **new** array (slow inside loops)
```python
np.append(a1, a2, axis=0)
np.insert(a1, 3, [69, 420])    # no axis -> flattens first
np.delete(a1, 2)               # no axis -> flattens first
np.delete(a1, 1, axis=0)       # removes 2nd row
```

## Matrix Operations
- **Lists vs Arrays**:
```python
l1, l2 = [1, 2], [3, 4]
l1 * 3                        # repeats the list
l1 + l2                       # joins the lists
np.array(l1) * 3              # [3 6]  -> Scalar Multiplication
np.array(l1) + np.array(l2)   # [4 6]  -> Element-wise Addition
```
- `*` is **element-wise**, `@` is **Matrix Multiplication** (`(m,n) @ (n,k)` -> `(m,k)`)
```python
A = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([3.0, 5.0])
A @ A; A * A
np.dot(b, b)               # dot product
np.linalg.det(A)
np.linalg.inv(A)
np.linalg.pinv(A)          # works even if not invertible
np.linalg.solve(A, b)      # solves Ax = b, better than inv(A) @ b
np.linalg.norm(b)          # length of vector
np.linalg.matrix_rank(A)
np.linalg.eig(A)           # eigenvalues, eigenvectors
```

## File Handling
```python
data = np.arange(12).reshape(3, 4)
np.save("arr.npy", data)                 # one array
np.load("arr.npy")
np.savez("many.npz", x=data, y=data.T)   # many arrays
np.load("many.npz")["x"]
np.savetxt("arr.csv", data, delimiter=",")
np.loadtxt("arr.csv", delimiter=",")
np.genfromtxt("arr.csv", delimiter=",")  # handles missing values
```
- The folder in the path must *already exist*

## NumPy in ML
- [[Linear Regression#Feature Scaling|Z-Score]]: `{python}(X - X.mean(axis=0)) / X.std(axis=0)`
- [[Linear Regression#Model|Prediction]]: `{python}y_hat = X @ w + b`
- [[Linear Regression#Cost Function|Cost]]: `{python}J = np.mean((y_hat - y)**2) / 2`
- [[Logistic Regression#Model|Sigmoid]]: `{python}1 / (1 + np.exp(-z))`
- Gradient: `{python}dw = X.T @ (y_hat - y) / m`