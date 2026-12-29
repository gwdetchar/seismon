"""
models.py : Primary script of SEISMON framework to make ground motion predictions [um/s] 
at the GW detectors from initial USGS earthquake parameters acquired using the 
USGS PDL client.

# Make sure USGS PDL client is running

# Specify correct path & settings in the input/config.yaml file

# To Initialize the database:
python models.py --init_db

# To purge all the events 
python models.py --purge

# Normal execution (once thee database is configured)
python models.py --config input/config.yaml

 

"""

from datetime import datetime, date
import simplejson as json
import enum
import os
import glob
import logging
from lxml.etree import XMLSyntaxError
import time
import copy
import configparser
import pickle

from astropy import table
from astropy import coordinates
from astropy import units as u
from astropy.time import Time, TimeDelta
import pkg_resources
import numpy as np
import pandas as pd
from os.path import basename,splitext 

import sqlalchemy as sa
from sqlalchemy.ext.associationproxy import association_proxy
from sqlalchemy.ext.declarative import declarative_base, declared_attr
from sqlalchemy.orm import sessionmaker, scoped_session, relationship
from sqlalchemy.orm.exc import NoResultFound
from sqlalchemy import func, exists
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import create_engine  
#from arrow.arrow import Arrow

from obspy.geodetics.base import gps2dist_azimuth
from obspy.taup import TauPyModel
from obspy.taup.utils import get_phase_names

import seismon
from seismon import (eqmon, utils)
from seismon.config import app
from seismon.product_watch import product_notifications

from flask_login.mixins import UserMixin
from flask_sqlalchemy import SQLAlchemy




#-------------Initialize Global Variables (dont, change modified inside functions)---------------
# 
FLAG_is_llo_gpr_model_loaded = 0 # 1 if model for eqmon.gprPrediction loaded
FLAG_is_lho_gpr_model_loaded = 0
#-----------------------------------------



db = SQLAlchemy(app)

DBSession = scoped_session(sessionmaker())
EXECUTEMANY_PAGESIZE = 50000
utcnow = func.timezone('UTC', func.current_timestamp())

data_types = {
    int: 'int',
    float: 'float',
    bool: 'bool',
    dict: 'dict',
    str: 'str',
    list: 'list'
    }


class Encoder(json.JSONEncoder):
    """Extends json.JSONEncoder with additional capabilities/configurations."""
    def default(self, o):
        if isinstance(o, (datetime, Arrow, date)):
            return o.isoformat()

        elif isinstance(o, bytes):
            return o.decode('utf-8')

        elif hasattr(o, '__table__'):  # SQLAlchemy model
            return o.to_dict()

        elif o is int:
            return 'int'

        elif o is float:
            return 'float'

        elif type(o).__name__ == 'ndarray': # avoid numpy import
            return o.tolist()

        elif type(o).__name__ == 'DataFrame':  # avoid pandas import
            o.columns = o.columns.droplevel('channel')  # flatten MultiIndex
            return o.to_dict(orient='index')

        elif type(o) is type and o in data_types:
            return data_types[o]

        return json.JSONEncoder.default(self, o)

def to_json(obj):
    return json.dumps(obj, cls=Encoder, indent=2, ignore_nan=True)

class BaseMixin(object):
    query = DBSession.query_property()
    id = sa.Column(sa.Integer, primary_key=True)
    created_at = sa.Column(sa.DateTime, nullable=False, default=utcnow)
    modified = sa.Column(sa.DateTime, default=utcnow, onupdate=utcnow,
                         nullable=False)

    @declared_attr
    def __tablename__(cls):
        return cls.__name__.lower() + 's'

    __mapper_args__ = {'confirm_deleted_rows': False}

    def __str__(self):
        return to_json(self)

    def __repr__(self):
        attr_list = [f"{c.name}={getattr(self, c.name)}"
                     for c in self.__table__.columns]
        return f"<{type(self).__name__}({', '.join(attr_list)})>"

    def to_dict(self):
        if sa.inspection.inspect(self).expired:
            DBSession().refresh(self)
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def get_if_owned_by(cls, ident, user, options=[]):
        obj = cls.query.options(options).get(ident)

        if obj is not None and not obj.is_owned_by(user):
            raise AccessError('Insufficient permissions.')

        return obj

    def is_owned_by(self, user):
        raise NotImplementedError("Ownership logic is application-specific")

    @classmethod
    def create_or_get(cls, id):
        obj = cls.query.get(id)
        if obj is not None:
            return obj
        else:
            return cls(id=id)

Base = declarative_base(cls=BaseMixin)

# The db has to be initialized later; this is done by the app itself
# See `app_server.py`
def init_db(user, database, password=None, host=None, port=None):
    url = 'postgresql://{}:{}@{}:{}/{}'
    url = url.format(user, password or '', host or '', port or '', database)

    conn = sa.create_engine(url, client_encoding='utf8')
#                            executemany_mode='values',
#                            executemany_values_page_size=EXECUTEMANY_PAGESIZE)

    DBSession.configure(bind=conn)
    Base.metadata.bind = conn

    return conn


class Earthquake(Base):
    """Earthquake information"""

    event_id = sa.Column(
        sa.String,
        unique=True,
        nullable=False,
        comment='Earthquake ID')

    lat = sa.Column(
        sa.Float,
        nullable=False,
        comment='Latitude')

    lon = sa.Column(
        sa.Float,
        nullable=False,
        comment='Longitude')

    depth = sa.Column(
        sa.Float,
        nullable=False,
        comment='Depth')

    magnitude = sa.Column(
        sa.Float,
        nullable=False,
        comment='Magnitude',
        index=True)

    date = sa.Column(
        sa.DateTime,
        nullable=False,
        comment='UTC event timestamp',
        index=True)

    sent = sa.Column(
        sa.DateTime,
        nullable=False,
        comment='UTC sent timestamp')

    predictions = relationship(lambda: Prediction)


class Ifo(Base):
    """Detector information"""

    id = sa.Column(sa.Integer, primary_key=True)

    ifo = sa.Column(
        sa.String,
        unique=True,
        nullable=False,
        comment='Detector name')

    lat = sa.Column(
        sa.Float,
        nullable=False,
        comment='Latitude')

    lon = sa.Column(
        sa.Float,
        nullable=False,
        comment='Longitude')

    predictions = relationship(lambda: Prediction)


class Prediction(Base):
    """Prediction information"""

    id = sa.Column(sa.Integer, primary_key=True)

    event_id = sa.Column(
        sa.String,
        sa.ForeignKey(Earthquake.event_id),
        nullable=False,
        comment='Earthquake ID')

    ifo = sa.Column(
        sa.String,
        sa.ForeignKey(Ifo.ifo),
        nullable=False,
        comment='Detector name')        

    magnitude = sa.Column(
        sa.Float,
        nullable=False,
        comment='Magnitude')

    depth = sa.Column(
        sa.Float,
        nullable=False,
        comment='Depth')        

    lat = sa.Column(
        sa.Float,
        nullable=False,
        comment='Latitude')    

    lon = sa.Column(
        sa.Float,
        nullable=False,
        comment='Longitude')                
                                                                 

    d = sa.Column(
        sa.Float,
        nullable=False,
        comment='Distance [km]')

    p = sa.Column(
        sa.DateTime,
        nullable=False,
        comment='P-wave time')

    s = sa.Column(
        sa.DateTime,
        nullable=False,
        comment='S-wave time')

    r2p0 = sa.Column(
           sa.DateTime,
           nullable=False,
           comment='R-2.0 km/s-wave time')

    r3p5 = sa.Column(
           sa.DateTime,
           nullable=False,
           comment='R-3.5 km/s-wave time')

    r5p0 = sa.Column(
           sa.DateTime,
           nullable=False,
           comment='R-5.0 km/s-wave time')

    rfamp = sa.Column(
            sa.Float,
            nullable=False,
            comment='ML-based Earthquake amplitude predictions [um/s]')
    
    rfamp_std = sa.Column(
        sa.Float,
        nullable=False,
        comment='std for ML-based Earthquake amplitude predictions [um/s]')
    
    rfamp_linear = sa.Column(
            sa.Float,
            nullable=False,
            comment='PowerLawFit-based Earthquake amplitude predictions [um/s]')    

    #(added by NM on 04/10/21)
    rfamp_measured = sa.Column(
            sa.Float,
            nullable=False,
            comment='Earthquake amplitude measured [um/s]')

    lockloss = sa.Column(
               sa.INT,
               nullable=False,
               comment='Earthquake lockloss prediction')


class llo_catalogue(Base):
    """LLO catalogue information"""

    event_id = sa.Column(
        sa.String,
        #sa.ForeignKey(Earthquake.event_id),
        nullable=False,
        comment='Earthquake ID')

    time= sa.Column(
            sa.String,
            nullable=False,
            comment='time')                      

    latitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ latitude')   

    longitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ longitude')                                   

    depth = sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ depth')    

    mag= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ Magnitude')               

    place = sa.Column(
        sa.String,
        nullable=False,
        comment='EQ Place')   


    SNR = sa.Column(
            sa.Float,
            nullable=False,
            comment='Signal-to-Noise Ratio')          


    peak_data_um_mean_subtracted = sa.Column(
            sa.Float,
            nullable=False,
            comment='Earthquake amplitude predictions [um/s]')      


class lho_catalogue(Base):
    """LLO catalogue information"""

    event_id = sa.Column(
        sa.String,
        #sa.ForeignKey(Earthquake.event_id),
        nullable=False,
        comment='Earthquake ID')

    time= sa.Column(
            sa.String,
            nullable=False,
            comment='time')                      

    latitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ latitude')   

    longitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ longitude')                                   

    depth = sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ depth')    

    mag= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ Magnitude')               

    place = sa.Column(
        sa.String,
        nullable=False,
        comment='EQ Place')   


    SNR = sa.Column(
            sa.Float,
            nullable=False,
            comment='Signal-to-Noise Ratio')          


    peak_data_um_mean_subtracted = sa.Column(
            sa.Float,
            nullable=False,
            comment='Earthquake amplitude predictions [um/s]')     

class virgo_catalogue(Base):
    """LLO catalogue information"""

    event_id = sa.Column(
        sa.String,
        #sa.ForeignKey(Earthquake.event_id),
        nullable=False,
        comment='Earthquake ID')

    time= sa.Column(
            sa.String,
            nullable=False,
            comment='time')                      

    latitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ latitude')   

    longitude= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ longitude')                                   

    depth = sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ depth')    

    mag= sa.Column(
            sa.Float,
            nullable=False,
            comment='EQ Magnitude')               

    place = sa.Column(
        sa.String,
        nullable=False,
        comment='EQ Place')   


    SNR = sa.Column(
            sa.Float,
            nullable=False,
            comment='Signal-to-Noise Ratio')          


    peak_data_um_mean_subtracted = sa.Column(
            sa.Float,
            nullable=False,
            comment='Earthquake amplitude predictions [um/s]')                 


def compute_predictions(earthquake, ifo):

    Dist, Ptime, Stime, Rtwotime, RthreePointFivetime, Rfivetime = compute_traveltimes(earthquake, ifo) 
    Rfamp, Lockloss,Rfamp_powerLawFit, Rfamp_std = compute_amplitudes(earthquake, ifo)
    
    # make sure Rfamp etc is in float 
    Rfamp = float(Rfamp)
    Rfamp_std = float(Rfamp_std)
    Rfamp_powerLawFit = float(Rfamp_powerLawFit)

    #PRINT: only LLO/LHO
    if ifo.ifo.lower()=='llo' or ifo.ifo.lower()=='lho' :
        print('Prediction for event: {} with mag: {:0.2f} at IFO: {}'.
            format(earthquake.event_id,earthquake.magnitude,ifo.ifo))
        print('....... Linear-prediction:{:0.2f} um/s'.format(Rfamp_powerLawFit))
        print('....... ML-prediction:{:0.2f} um/s'.format(Rfamp))
        print('-----------------------------------------------')
   


    DBSession().merge(Prediction(event_id=earthquake.event_id,
                                 ifo=ifo.ifo,
                                 magnitude=earthquake.magnitude,
                                 depth=earthquake.depth,
                                 lat=earthquake.lat,
                                 lon=earthquake.lon,
				                 d=Dist,
                                 p=Ptime,
                                 s=Stime,
                                 r2p0=Rtwotime,
                                 r3p5=RthreePointFivetime,
                                 r5p0=Rfivetime,
                                 rfamp=Rfamp,
                                 rfamp_std=Rfamp_std,
                                 rfamp_linear=Rfamp_powerLawFit,
                                 rfamp_measured=-1,
                                 lockloss=int(Lockloss)))
    DBSession().commit()


def compute_traveltimes(earthquake, ifo):

    seismon_path = os.path.dirname(seismon.__file__)
    script_path = os.path.join(seismon_path,'input')

    depth = earthquake.depth
    eqtime = Time(earthquake.date, format='datetime')
    eqlat = earthquake.lat
    eqlon = earthquake.lon
    ifolat = ifo.lat
    ifolon = ifo.lon

    distance,fwd,back = gps2dist_azimuth(eqlat,
                                         eqlon,
                                         ifolat,
                                         ifolon)
    Dist = distance/1000
    degree = (distance/6370000)*(180/np.pi)

    model = TauPyModel(model="iasp91")

    Rtwotime = eqtime+TimeDelta(distance/2000.0 * u.s)
    RthreePointFivetime = eqtime+TimeDelta(distance/3500.0 * u.s)
    Rfivetime = eqtime+TimeDelta(distance/5000.0 * u.s)

    # A depth phase such as sP starts as S but arrives as P. Use TauP's
    # standard body-wave groups, including upgoing and core phases.
    p_phases = get_phase_names("ttp")
    s_phases = get_phase_names("tts")
    try:
        arrivals = model.get_travel_times(source_depth_in_km=depth,
                                          distance_in_degree=degree,
                                          phase_list=p_phases + s_phases)
    except Exception:
        Ptime, Stime = Rtwotime, Rtwotime
    else:
        # TauP returns arrivals in increasing travel time.
        p = next((a for a in arrivals if a.name in p_phases), None)
        s = next((a for a in arrivals if a.name in s_phases), None)
        if p is None or s is None:
            raise ValueError("No P or S arrival at depth %s km, distance %s deg"
                             % (depth, degree))
        Ptime = eqtime + TimeDelta(p.time * u.s)
        Stime = eqtime + TimeDelta(s.time * u.s)

    return Dist, Ptime.datetime, Stime.datetime, Rtwotime.datetime, RthreePointFivetime.datetime, Rfivetime.datetime


def compute_amplitudes(earthquake, ifo):
    
    # global variables (that gets modified globally)
    global FLAG_is_llo_gpr_model_loaded 
    global FLAG_is_lho_gpr_model_loaded

    global llo_model
    global lho_model
    

    seismon_path = os.path.dirname(seismon.__file__)
    script_path = os.path.join(seismon_path,'input')

    depth = earthquake.depth
    eqtime = Time(earthquake.date, format='datetime')
    eqlat = earthquake.lat
    eqlon = earthquake.lon
    mag = earthquake.magnitude


   
    '''
    # OLD-SEISMON

    ifolat = ifo.lat
    ifolon = ifo.lon

    if ifo.ifo == "LLO":
        trainFile = os.path.join(script_path,'LLO_processed_USGS_global_EQ_catalogue.csv')
        catalogue_name = 'llo_catalogues'
    elif ifo.ifo == "Virgo":
        trainFile = os.path.join(script_path,'LHO_processed_USGS_global_EQ_catalogue.csv')
        catalogue_name = 'virgo_catalogues'
    else:
        trainFile = os.path.join(script_path,'LHO_processed_USGS_global_EQ_catalogue.csv')
        catalogue_name = 'lho_catalogues'


    # Read from the SQL database 
    try:
        trainData = pd.read_sql_query('select * from public.{}'.format(catalogue_name),con=conn)  
        if trainData.empty:
            print('trainData DataFrame is empty! Update EQ Catalogue Database !!!')
            print('Reverting back to CSV based data fetching.')
            trainData = pd.read_csv(trainFile)

    except Exception as Excep: 
        print(Excep)
        print('Error occured. Could not connect to database. Reverting back to CSV based data fetching.')
        trainData = pd.read_csv(trainFile)

    thresh=0.1 #used to limit the geographical extend (latitude & longitude) to search around the current event
    predictor='peak_data_um_mean_subtracted'
    predicted_peak_amplitude,LocklossTag,Rfamp_sigma,LocklossTag_sigma,TD = eqmon.make_prediction(trainData,
                    eqlat,
                    eqlon,
                    mag,
                    depth,
                    ifolat,
                    ifolon,
                    thresh,predictor,locklossMotionThresh)
    #print(TD)                    
    '''
    

    # call powerLawFit for comparison
    Y_pred_powerLawFit,Y_pred_st_powerLawFit = eqmon.powerLawFit(ifo,eqlat,eqlon,mag,depth)   

    # NEW GPR-SEISMON
    # load model using pickle

    #TOFIX: (currently  GEO,Virgo uses LHO GPR model)
    if ifo.ifo.upper()=="LLO": 
        model_name = "gpr_model_LLO.dump"
    else:
        model_name = "gpr_model_LHO.dump"

    model_fullname = os.path.join(seismon_path,model_path,model_name)

    # LOAD IFO Specific GPR Models (just once)
    if ifo.ifo.lower() == "llo":  
        # LLO      
        if FLAG_is_llo_gpr_model_loaded==0:
            llo_model= pickle.load(open(model_fullname,"rb"))
            model=llo_model
            FLAG_is_llo_gpr_model_loaded=1
        else:
            model=llo_model
    else:     
        # CHECK: Currently lho_model used for lho/virgo/geo
        # LHO  
        if FLAG_is_lho_gpr_model_loaded==0:
            lho_model= pickle.load(open(model_fullname,"rb"))
            model=lho_model
            FLAG_is_lho_gpr_model_loaded=1
        else:
            model=lho_model              

    # call gprPredict 
    Y_pred,Y_pred_std,model = eqmon.gprPredict(0,model_fullname,model,ifo,eqlat,eqlon,mag,depth)
    
    '''
    # CHECK: Since GPR-model is only trained onn events with Mag>5.5. Set others ->0
    if mag < min_eq_magnitude:
        print('magnitude ({:0.2f}) less than min_eq_magnitude'.format(mag))
        print('Setting GPR-predicted amplitude to zero')
        Y_pred=0
        Y_pred_std=0
    '''


    
    
    # set LocklossTag FLAG
    if Y_pred > locklossMotionThresh*1e-6: # Y_pred is in um/s, while locklossMotionThresh is in m/s
        LocklossTag = 1
    else:
        LocklossTag = 0
    predicted_peak_amplitude = Y_pred
    return predicted_peak_amplitude, LocklossTag, Y_pred_powerLawFit,Y_pred_std





def ingest_ifos():

    ifos = {"LHO": {'Latitude': 46.6475, 'Longitude': -119.5986},
            "LLO": {'Latitude': 30.4986, 'Longitude': -90.7483},
            "GEO": {'Latitude': 52.246944, 'Longitude': 9.80833},
            "VIRGO": {'Latitude': 43.631389, 'Longitude': 10.505},
            "KAGRA": {'Latitude': 36.4119, 'Longitude': 137.3058}}

    for det in ifos.keys():
        DBSession().merge(Ifo(ifo=det,
                              lat=ifos[det]["Latitude"],
                              lon=ifos[det]["Longitude"]))
    DBSession().commit()

def _read_product(folder, event_name):
    """Return the preferred PDL product, or leave it for a later scan."""
    for filename, reader in (("eqxml.xml", eqmon.read_eqxml),
                             ("quakeml.xml", eqmon.read_quakeml)):
        path = os.path.join(folder, filename)
        if not os.path.isfile(path):
            continue
        try:
            return reader(path, event_name)
        except XMLSyntaxError as exc:
            # The producer may still be writing this file.
            logging.warning("Cannot parse %s, will retry: %s", path, exc)
            return None
        except OSError:
            # lxml can raise a plain OSError if the file vanished after isfile.
            # Do not hide errors reading other inputs such as travel-time tables.
            if os.path.isfile(path):
                raise
            return None
    return None


def ingest_earthquakes(config, lookback, repeat=False):
    lookbackTD = TimeDelta(lookback, format='jd')
    folders = glob.glob(os.path.join(config["pdlcient"]["directory"], "*"))
    for folder in folders:
        eventName = os.path.basename(folder)
        dataFolder = os.path.join(folder, eventName[:2])
        for timeFolder in sorted(glob.glob(os.path.join(dataFolder, "*"))):
            marker = os.path.join(timeFolder, "eqxml.txt")
            if not repeat and os.path.isfile(marker):
                continue

            attributeDic = _read_product(timeFolder, eventName)
            if not attributeDic or "GPS" not in attributeDic or "Magnitude" not in attributeDic:
                continue

            date = Time(attributeDic["Time"], format='isot', scale='utc')
            if Time.now() - date <= lookbackTD:
                event_id = attributeDic["eventName"]
                if not Earthquake.query.filter_by(event_id=event_id).all():
                    try:
                        sent = Time(attributeDic["Sent"], format='isot', scale='utc')
                    except (KeyError, TypeError, ValueError):
                        sent = date

                    session = DBSession()
                    session.merge(Earthquake(depth=attributeDic["Depth"],
                                             lat=attributeDic["Latitude"],
                                             lon=attributeDic["Longitude"],
                                             event_id=event_id,
                                             magnitude=attributeDic["Magnitude"],
                                             date=date.datetime,
                                             sent=sent.datetime))
                    session.commit()
                    print('Ingested event: %s' % event_id)

            # Only acknowledge committed, duplicate or expired products. A
            # directory removed by PDL cleanup must not stop the next event.
            try:
                with open(marker, "w") as stream:
                    stream.write("Done")
            except (FileNotFoundError, NotADirectoryError):
                continue


def run_seismon(purge=False, init_db=False):

    if purge:
        sys_command = "find %s/* -type d -mtime +7 -exec rm -rf {} \;" % config["pdlcient"]["directory"]
        os.system(sys_command)

    if init_db:
        
        # Upload Past EQ events from CSV to the Database
        seismon_path = os.path.dirname(seismon.__file__)
        testpath = os.path.join(seismon_path,'tests')
        dataframe2database = os.path.join(testpath,'test_upload_pandas_table_to_database.py')
        os.system('python {}'.format(dataframe2database))

        ingest_earthquakes(config, args.lookback, repeat=True)
    else:
        ingest_earthquakes(config, args.lookback)

    # get only those earthquakes that are big enough and don't yet have predictions
    ifos = Ifo.query.all()
    min_mag = float(config['database']['min_eq_magnitude'])
    eqs = Earthquake.query.filter(Earthquake.magnitude >= min_mag).filter(
        ~exists().where(
            Prediction.event_id == Earthquake.event_id
        )
    ).all()

    for eq in eqs:
        for det in ifos:
            compute_predictions(eq, det)

            # (added by NM on 02/10/21) Sent event to Caltech machine
            # (added by NM on 03/10/21) KeyError for: sent = Time(attributeDic["Sent"], format='isot', scale='utc')
            try:
                mydict={'event_id':eq.event_id,'lat':eq.lat,'lon':eq.lon,'magnitude':eq.magnitude,'depth':eq.depth,'event_time':str(eq.date),'sent':str(eq.sent),'created_at':str(eq.created_at),'modified':str(eq.modified)}
            except:
                mydict={'event_id':eq.event_id,'lat':eq.lat,'lon':eq.lon,'magnitude':eq.magnitude,'depth':eq.depth,'event_time':str(eq.date),'sent':str(eq.date),'created_at':str(eq.created_at),'modified':str(eq.modified)}



            event_filename='./tests/new_events/{0}.csv'.format(eq.event_id)
            pd.DataFrame([mydict]).to_csv(event_filename, index=False)
            syscmd='scp {0} {1}@{2}:{3}'.format(event_filename,ldg_uname,ldg_cluster,ldg_cluster_pdl_client_event_folder)
            # only sent once while looping over ifos
            if FLAG_send_pdl_event_to_ldg == 1:
                if det.ifo=="LHO":
                    try:
                        print('attempting to send the new event file {0} to Caltech machine'.format(event_filename))
                        os.system(syscmd)
                        print('File sent.')
                    except:
                        print('unable to send the file to Caltech machine')
                        pass


            # Print Predictions, for debugging purpose
            '''
            try:   #(modified by NM, 03/02/22) 
                # uncomment below to print predictions
                preds = Prediction.query.filter_by(event_id=eq.event_id,ifo=det.ifo).all()
                [print(val) for val in preds]

            except:
                pass
           '''




def _run_scans(changed, interval, purge=False, init_db=False):
    """Keep ingestion on one thread, including scans requested during a scan."""
    while True:
        changed.clear()
        print('Looking for some earthquakes to analyze!')
        run_seismon(purge=purge, init_db=init_db)
        deadline = time.monotonic() + interval
        while changed.wait(max(0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                break
            changed.clear()
            # Notifications must not trigger extra maintenance runs.
            run_seismon()


if __name__ == "__main__":

    from argparse import ArgumentParser
    parser = ArgumentParser()

    parser.add_argument('-i', '--init_db', action='store_true', default=False)
    parser.add_argument('-p', '--purge', action='store_true', default=False)
    parser.add_argument('-C', '--config', default='input/config.yaml')
    parser.add_argument('-l', '--lookback', default=7, help='lookback in days')
    parser.add_argument('--watch', action='store_true',
                        help='Wake on PDL product changes between timed scans '
                             '(requires seismon[watch])')
    parser.add_argument("-d", "--debug", action="store_true", default=False)

    args = parser.parse_args()

    if not os.path.isfile(args.config):
        print('Missing config file: %s' % args.config)
        exit(1)

    config = configparser.ConfigParser()
    config.read(args.config)

    # Fetch from config
    # [database]
    min_eq_magnitude = float(config['database']['min_eq_magnitude'])
    # [eq_prediction]
    locklossMotionThresh =  float(config['eq_prediction']['locklossMotionThresh'])
    model_path = config['eq_prediction']['model_path']
    # [ldg_params]
    FLAG_send_pdl_event_to_ldg= int(config['ldg_params']['FLAG_send_pdl_event_to_ldg'])
    ldg_uname = config['ldg_params']['ldg_uname']
    ldg_cluster = config['ldg_params']['ldg_cluster']
    ldg_cluster_pdl_client_event_folder = config['ldg_params']['ldg_cluster_pdl_client_event_folder']

    conn = init_db(config['database']['user'],
                   config['database']['database'],
                   password=config['database']['password'],
                   host=config['database']['host'],
                   port=config['database']['port'])

    if args.init_db:
        print(f'Creating tables on database {conn.url.database}')
        Base.metadata.drop_all()
        Base.metadata.create_all()

        print('Refreshed tables:')
        for m in Base.metadata.tables:
            print(f' - {m}')
        ingest_ifos()

    if args.debug:
        run_seismon(purge=args.purge, init_db=args.init_db)
        exit(0)

    interval = int(config['eq_prediction']['sleep_time_secs'])
    with product_notifications(config["pdlcient"]["directory"], args.watch) as changed:
        _run_scans(changed, interval, purge=args.purge, init_db=args.init_db)
