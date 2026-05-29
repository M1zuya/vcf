import numpy as np

def float2pcm(data):
    """pcm float32 to int16
    Args:
        audio(numpy.array): numpy.float32
    Returns:
        audio(numpy.array): numpy.int16
    """
    if data.dtype == np.float32:
        # print('in float to pcm float32 ----------------------------')
        bits = np.iinfo(np.int16).bits
        data = data * (2 ** (bits - 1))
        data = data.astype("int16")
    # print(type(data), data.dtype)
    return data

# def float2pcm(sig, dtype='int16'):
#     sig = np.asarray(sig)
#     if sig.dtype.kind != 'f':
#         raise TypeError("'sig' must be a float array")
#     dtype = np.dtype(dtype)
#     if dtype.kind not in 'iu':
#         raise TypeError("'dtype' must be an integer type")
    
#     i = np.iinfo(dtype)
#     abs_max = 2 ** (i.bits - 1)
#     offset = i.min + abs_max
#     return (sig * abs_max + offset).clip(i.min, i.max).astype(dtype)

def pcm2float(data):
    """pcm int16 to float32
    Args:
        audio(numpy.array): numpy.int16
    Returns:
        audio(numpy.array): numpy.float32
    """
    if data.dtype == np.int16:
        data = data.astype("float32")
        bits = np.iinfo(np.int16).bits
        data = data / (2**(bits - 1))
    return data