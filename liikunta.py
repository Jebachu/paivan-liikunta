import streamlit as st
from streamlit_folium import st_folium
import pandas as pd
import folium
import numpy as np
from math import radians, cos, sin, asin, sqrt
from scipy.signal import butter, filtfilt

REPO = "https://raw.githubusercontent.com/Jebachu/paivan-liikunta/main/"
KIIHTYVYYS_URL = REPO + "Linear%20Acceleration.csv"
GPS_URL = REPO + "Location.csv"

KOMPONENTTI = "y"   
ALKU = 0            
LOPPU = 0           
CUTOFF = 3.5        


# FUNKTIOT 
def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


def haversine(lon1, lat1, lon2, lat2):
    """Kahden pisteen välinen etäisyys kilometreinä."""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  
    return c * r


# DATAN LUKU 
df_acc = pd.read_csv(KIIHTYVYYS_URL)
df_loc = pd.read_csv(GPS_URL)

aika = "Time (s)"
komp = f"Linear Acceleration {KOMPONENTTI} (m/s^2)"

# epätarkka GPS-data pois
df_loc = df_loc[df_loc["Horizontal Accuracy (m)"] < 6]

alku = max(ALKU, df_loc["Time (s)"].min())
loppu = min(df_acc[aika].max() - LOPPU, df_loc["Time (s)"].max())
df_acc = df_acc[(df_acc[aika] >= alku) & (df_acc[aika] <= loppu)].reset_index(drop=True)
df_loc = df_loc[(df_loc["Time (s)"] >= alku) & (df_loc["Time (s)"] <= loppu)].reset_index(drop=True)

# SUODATUS JA ASKELMÄÄRÄ 
T = df_acc[aika].max() - df_acc[aika].min()   
n = len(df_acc)                               
fs = n / T                                    
nyq = fs / 2                                  
order = 3                                     

signaali = df_acc[komp] - df_acc[komp].mean()
df_acc["suodatettu"] = butter_lowpass_filter(signaali, CUTOFF, fs, nyq, order)

# Yksi askel 
askeleet_suodatus = 0
y = df_acc["suodatettu"]
for i in range(n-1):
    if y[i] < 0 and y[i+1] >= 0:
        askeleet_suodatus += 1

# FOURIER-ANALYYSI 
dt = 1 / fs                           
fourier = np.fft.fft(signaali.to_numpy(), n)     
psd = fourier * np.conj(fourier) / n             
freq = np.fft.fftfreq(n, dt)                     
L = np.arange(1, np.floor(n/2), dtype="int")     
spektri = pd.DataFrame({"taajuus": freq[L], "teho": psd[L].real})

# Askeltaajuus 
alue = spektri[(spektri["taajuus"] >= 1) & (spektri["taajuus"] <= CUTOFF)]
askeltaajuus = alue.loc[alue["teho"].idxmax(), "taajuus"]
askeleet_fourier = askeltaajuus * T

# GPS: MATKA, NOPEUS, ASKELPITUUS 
df_loc["distance_calc"] = np.zeros(len(df_loc))
for i in range(len(df_loc)-1):
    lon_1 = df_loc["Longitude (°)"][i]
    lon_2 = df_loc["Longitude (°)"][i+1]
    lat_1 = df_loc["Latitude (°)"][i]
    lat_2 = df_loc["Latitude (°)"][i+1]
    df_loc.loc[i+1, "distance_calc"] = haversine(lon_1, lat_1, lon_2, lat_2)
df_loc["total_distance"] = df_loc["distance_calc"].cumsum()

matka = df_loc["distance_calc"].sum()   # km
gps_kesto = df_loc["Time (s)"].max() - df_loc["Time (s)"].min()
keskinopeus = matka * 1000 / gps_kesto  # m/s
askelpituus = matka * 100000 / askeleet_suodatus  # cm

# VISUALISOINTI
st.title("Päivän liikunta")
st.write(f"Askelmäärä laskettuna suodatuksen avulla: {askeleet_suodatus} askelta")
st.write(f"Askelmäärä laskettuna Fourier-analyysin avulla: {askeleet_fourier:.0f} askelta")
st.write(f"Keskinopeus: {keskinopeus:.1f} m/s")
st.write(f"Kokonaismatka: {matka:.2f} km")
st.write(f"Askelpituus: {askelpituus:.0f} cm")

st.header(f"Suodatetun kiihtyvyysdatan {KOMPONENTTI}-komponentti")
st.line_chart(df_acc.iloc[::5], x=aika, y="suodatettu",
              x_label="Aika [s]", y_label="Suodatettu kiihtyvyys [m/s²]")

st.header("Tehospektri")
st.line_chart(spektri[spektri["taajuus"] <= 10], x="taajuus", y="teho",
              x_label="Taajuus [Hz]", y_label="Teho")

st.header("Karttakuva")
lat1 = df_loc["Latitude (°)"].mean()
lon1 = df_loc["Longitude (°)"].mean()
my_map = folium.Map(location=[lat1, lon1], zoom_start=15)
folium.PolyLine(df_loc[["Latitude (°)", "Longitude (°)"]].values.tolist(),
                color="blue", weight=3.5, opacity=1).add_to(my_map)
st_map = st_folium(my_map, width=700, height=500)