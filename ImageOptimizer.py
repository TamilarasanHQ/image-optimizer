import numpy as np
from time import perf_counter
#Create a setup(create images)
raw_batch = np.random.randint(0,255,size=(8000,256,256,3),dtype=np.uint8)
raw_batch = raw_batch[:,64:192,64:192,:]
print(raw_batch.flags)
#Transpose the array 
transposed_batch = np.transpose(raw_batch, (0,3,1,2))
#Change into contiguous
final_batch = np.ascontiguousarray(transposed_batch)
print(final_batch.flags)
#Estimate time differenece
def suming():
    total=0
    start = perf_counter()
    transposed_batch_int = transposed_batch.astype(np.int64)
    for i in range(transposed_batch_int.shape[0]):
        for j in range(transposed_batch_int.shape[1]):
            total += transposed_batch_int[i,j,0,0]
            
    end = perf_counter()
    print(f"Elapsed time: {end - start} seconds")
  
def add():
    total=0
    start = perf_counter()
    final_batch_int = final_batch.astype(np.int64)
    for i in range(final_batch_int.shape[0]):
        for j in range(final_batch.shape[1]):
            total += final_batch_int[i,j,0,0]
            
    end = perf_counter()
    print(f"Elapsed time: {end - start} seconds")
s = suming()
d = add()
#Datatype of final result
print(f"Data type : {final_batch.dtype}")