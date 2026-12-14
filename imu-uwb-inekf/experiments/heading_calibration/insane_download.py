"""Obtain selected public sensor CSVs only. Validate ZIP member CRCs before writing them."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import build_opener,ProxyHandler,Request
from zlib import crc32
from csv import DictReader
from hashlib import sha256
import time

ROOT = Path("E:/datasets/insane")
URL = "https://cns-data.aau.at/insane-dataset/"
SESSIONS = ["transition_1","transition_2","transition_3","indoor_3"]
NEED = ("README.txt","time_offset.yaml","time_info.yaml","uwb_range.csv","LICENSE",
        "px4_imu.csv","ground_truth_80hz.csv","transition_gt_in_moap.csv")
CHUNK = 640*1024


def read_range(session,bounds):
    url = URL+session+"_sensors.zip"
    for attempt in range(4):
        try:
            client = build_opener(ProxyHandler({}))
            with client.open(Request(url,headers={"Range":"bytes="+bounds}),timeout=40) as stream:
                if stream.status!=206:
                    raise ValueError("Need HTTP byte ranges")
                start,end = stream.headers["Content-Range"].split()[1].split("/")
                a,b = map(int,start.split("-"))
                body = stream.read()
                if len(body)!=b-a+1 or (not bounds.startswith("-") and bounds!=start):
                    raise ValueError("Range mismatch")
                return a,body,int(end)
        except OSError:
            if attempt==3:
                raise
            time.sleep(1+attempt)


def directory(session):
    start,tail,total = read_range(session,"-8192")
    f = BytesIO()
    f.seek(start)
    f.write(tail)
    return f,ZipFile(f).infolist(),total


def get():
    with ThreadPoolExecutor(6) as pool:
        files,requests = {},{}
        for session,(f,entries,total) in zip(SESSIONS,pool.map(directory,SESSIONS)):
            wanted = []
            for j,entry in enumerate(entries):
                name = Path(entry.filename).name
                if name not in NEED and not (session=="indoor_3" and name=="mocap_vehicle_data.csv"):
                    continue
                key = session+"/"+entry.filename.split("/",1)[1]
                dest = ROOT/key
                if not dest.resolve().is_relative_to((ROOT/session).resolve()):
                    raise ValueError("Unexpected archive path")
                if dest.exists():
                    if dest.stat().st_size!=entry.file_size or crc32(dest.read_bytes())!=entry.CRC:
                        raise ValueError(f"Unexpected existing sensor file {dest}")
                    continue
                wanted.append((entry.filename,dest))
                start = entry.header_offset
                stop = entries[j+1].header_offset if j+1<len(entries) else total
                for a in range(start,stop,CHUNK):
                    b = min(stop,a+CHUNK)-1
                    requests[pool.submit(read_range,session,f"{a}-{b}")] = session
            files[session] = (f,wanted)
        for i,task in enumerate(as_completed(requests),1):
            session = requests[task]
            a,body,_ = task.result()
            f,wanted = files[session]
            f.seek(a)
            f.write(body)
            if i%10==0:
                print("parts",i,len(requests),flush=True)
        for f,wanted in files.values():
            with ZipFile(f) as z:
                for name,dest in wanted:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(z.read(name))


def verified():
    manifest = Path(__file__).parent/"evidence/sensor_manifest.csv"
    with manifest.open(encoding="utf8") as f:
        rows = list(DictReader(f))
    if len(rows)!=30:
        raise ValueError("Incomplete INSANE file manifest")
    for row in rows:
        path = ROOT/row["path"]
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Unexpected manifest entry")
        if not path.exists():
            return False
        if sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(f"Archive contents differ for {path}")
    return True


if __name__=="__main__":
    if not verified():
        get()
        if not verified():
            raise RuntimeError("Missing sensor members")
    print("Verified 30 INSANE sensor and metadata files")
