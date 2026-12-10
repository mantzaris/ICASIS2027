"""Exercise the archive envelope and cohort assignments without processing audio or fitting models."""
import io
import struct
import sys
import zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fusion.archive import directory_entries,extract
from fusion.cohort import PARTITION,schedule
from fusion.storage import candidates, selected_ids
from plan.audit_portia_blocks import MINUTE,recording_start


def zip64_fixture():
    name=b"audio/member.wav"
    content=b"public range reader fixture" * 100
    compressor=zlib.compressobj(wbits=-15)
    packed=compressor.compress(content)+compressor.flush()
    crc=zlib.crc32(content)
    local=struct.pack("<4s5H3I2H",b"PK\x03\x04",45,0,8,0,0,crc,len(packed),len(content),len(name),0)
    payload=local+name+packed
    # The member begins on disk 0, crosses into disk 1, and has every optional ZIP64 field.
    extra=struct.pack("<HH3QI",1,28,len(content),len(packed),0,0)
    central=struct.pack("<4s6H3I5H2I",b"PK\x01\x02",45,45,0,8,0,0,crc,0xffffffff,0xffffffff,
                        len(name),len(extra),0,0xffff,0,0,0xffffffff)+name+extra
    split=60
    padding=b"Z"*1200
    center_at=len(payload)-split+len(padding)
    end=struct.pack("<4sQ2H2I4Q",b"PK\x06\x06",44,45,45,1,1,1,1,len(central),center_at)
    locator=struct.pack("<4sIQI",b"PK\x06\x07",1,center_at+len(central),2)
    final=struct.pack("<4s4H2IH",b"PK\x05\x06",1,1,1,1,len(central),center_at,0)
    disks=(payload[:split],payload[split:]+padding+central+end+locator+final)
    class MemoryParts:
        sizes=list(map(len,disks))
        def read(self,disk,offset,length):
            absolute=sum(self.sizes[:disk])+offset
            return b"".join(disks)[absolute:absolute+length]
    entries=directory_entries(MemoryParts(),{"member.wav","missing.wav"})
    assert set(entries)=={"member.wav"} and entries["member.wav"]["disk"]==0
    actual=extract(MemoryParts(),entries["member.wav"])
    assert actual==content and zlib.crc32(actual)==entries["member.wav"]["crc"]
    print("Split ZIP64 member crossing disks, header identities and optional fields passed.")


def cohort_checks():
    blocks=candidates(); mapping=schedule(blocks); reverse=schedule(list(reversed(blocks)))
    assert mapping==reverse
    assert len(blocks)==762 and len(selected_ids())==6568
    bytarget={n:b for b in blocks for n in b["target_ids"]}
    test={n for n,b in bytarget.items() if PARTITION[b["day"]]=="test"}
    donors=mapping["wrong_time_donors"]
    assert len(test)==741 and len(donors)==733 and set(donors)==set(donors.values())
    for recipient,donor in donors.items():
        x,y=recording_start(recipient),recording_start(donor)
        assert bytarget[recipient]["block_start_utc"]!=bytarget[donor]["block_start_utc"]
        assert x//(120*MINUTE)==y//(120*MINUTE) and x//MINUTE%10==y//MINUTE%10
    outage=set(mapping["outage_blocks"])
    assert len(outage)==78 and sum(bytarget[n]["block_start_utc"] in outage for n in test)==361
    for masks in mapping["orders"].values():
        assert all(sorted(order)==list(range(4)) for order in masks.values())
    print("Candidate IDs, nested orders, matched donors and outage denominators passed.")


if __name__=="__main__":
    zip64_fixture()
    cohort_checks()
