from train import *

for j, (key, data) in enumerate(cases("har")):
    if key == "HAR09":
        series = []
        for k in range(20):
            series.append(trial(data, 690000 + k))
            print(k, flush=True)
        np.save("repeat.npy", np.array(series))
        break
