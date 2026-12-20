# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Read table metadata and final settlements without decoding every hand again."""
import json
import sys
from pathlib import Path
decoder=json.JSONDecoder();tables=wins=caps=0;points=0.
def field(line,key):
    start=line.rfind('"'+key+'"');start=line.index(':',start)+1
    while line[start].isspace():start+=1
    return decoder.raw_decode(line,start)[0]
with open(sys.argv[1]) as source:
    header=json.loads(next(source))
    for line in source:
        own_line=next(source)
        prefix=line[:line.index('"hands"')].rstrip().rstrip(',')+'}'
        meta=json.loads(prefix)
        prefix=own_line[:own_line.index('"cards"')].rstrip().rstrip(',')+'}}'
        own=json.loads(prefix)['you'];seat=own['seat']
        if meta['fillers'][seat]:continue
        stacks=field(line,'stacks_after');equity=field(line,'equity_after')
        tables+=1;points+=equity[seat]
        alive=sum(v>0 for v in stacks);caps+=alive>1
        wins+=alive==1 and stacks[seat]>0
result={'tournament_id':header['tournament_id'],'scored_tables':tables,'outright_firsts':wins,'first_place_rate':wins/tables,'hand_cap_tables':caps,'mean_points':points/tables}
Path(sys.argv[2]).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
