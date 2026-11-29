import subprocess, zipfile, io, json, sys, struct
out={}
for i,n in ((11377389,1263404816),(11377566,2336232934)):
    u=f'https://dataverse.harvard.edu/api/access/datafile/{i}'; k=3_000_000
    d=subprocess.run(['curl','-sSL','--fail','-m','280','-r',f'{n-k}-{n-1}',u],capture_output=True)
    print(i,d.returncode,len(d.stdout),d.stderr[:150])
    if len(d.stdout)!=k: sys.exit('range failed')
    class P(io.RawIOBase):           # sparse view: only the tail is real, enough for the central directory
        def __init__(s): s.p=0
        def seekable(s): return True
        def readable(s): return True
        def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:n+o}[w]; return s.p
        def tell(s): return s.p
        def read(s,m=-1):
            m=n-s.p if m<0 else min(m,n-s.p); a=s.p-(n-k); assert a>=0,'central directory larger than tail'; s.p+=m; return d.stdout[a:a+m]
    z=zipfile.ZipFile(P())
    for f in z.infolist():
        if not f.is_dir(): out[f.filename]=[f.CRC,f.file_size]
json.dump(out,open(sys.argv[1],'w')); print(len(out),list(out.items())[:2],list(out.items())[-2:])
