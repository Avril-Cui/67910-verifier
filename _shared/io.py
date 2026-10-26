"""Lossless experiment serialization."""
def flatten(result):
    return {m+'__'+k:v for m,r in result.items() for k,v in r.items()}

def unpack(saved):
    methods = sorted({k.split('__')[0] for k in saved})
    return {m:{k.split('__')[1]:saved[k] for k in saved if k.startswith(m+'__')}
            for m in methods}
