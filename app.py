"""Local web demo using Python's standard-library HTTP server.

Run python app.py and open http://127.0.0.1:8000. It uses the frozen trained
model; it does not collect or upload preferences to an external service.
"""
import json
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from campusmatch import recommend
ROOT=Path(__file__).resolve().parent


def validate(profile,requirements):
    for key in ['budget','preferred_walk']:
        value=profile.get(key)
        if not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
            raise ValueError('Enter a positive finite '+key+'.')
    if profile.get('campus_target') not in ['engineering','main','south']:
        raise ValueError('Choose a supported campus destination.')
    for key in ['max_monthly_cost','additional_monthly_allowance','max_walk_minutes','min_area_per_person','min_bathroom_ratio']:
        value=requirements.get(key)
        if value is not None and (not isinstance(value,(int,float)) or not np.isfinite(value) or value<0):
            raise ValueError('Invalid requirement: '+key)


def handler(bundle,listings):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,directory=str(ROOT/'web'),**kwargs)

        def do_POST(self):
            if self.path!='/api/recommend':
                self.send_error(404);return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<1 or length>131072:raise ValueError('Invalid request size.')
                payload=json.loads(self.rfile.read(length));profile=payload['profile'];requirements=payload.get('requirements',{})
                validate(profile,requirements)
                rows=recommend(bundle,profile,requirements,listings)
                clean=json.loads(pd.DataFrame(rows).to_json(orient='records')) if rows else []
                result={'selected_model':bundle['selected_model'],'recommendations':clean,
                        'scope':'Actual listing snapshots; verify availability, full costs and unsupported lifestyle preferences.'}
                body=json.dumps(result).encode();self.send_response(200)
            except (ValueError,KeyError,TypeError) as error:
                body=json.dumps({'error':str(error)}).encode();self.send_response(400)
            self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)

    return Handler


if __name__=='__main__':
    bundle=joblib.load(ROOT/'models/campusmatch.joblib');listings=pd.read_csv(ROOT/'data/listings.csv')
    server=ThreadingHTTPServer(('127.0.0.1',8000),handler(bundle,listings))
    print('CampusMatch is running at http://127.0.0.1:8000. Press Ctrl+C to stop.')
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
