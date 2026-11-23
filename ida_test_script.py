import wetb

from wetb.hawc2.Hawc2io import ReadHawc2
from wetb.hawc2.sensor_search import SensorSearch

filename = r'C:\Users\ibesi\Downloads\wetb\dlb\report_generator\test_run\res_long\DLC12\DLC12_wsp25_wdir000_s2103.hdf5'
res = ReadHawc2(filename)
# breakpoint()
print(res(name=["tower","momentum"], operator="and"))
print([res(name=["tower","2"]), res(name=["momentum"])]) # first being and, second being or. might not be nivce if you have a list of sensors to pass