import numpy as np
from sklearn.tree import DecisionTreeClassifier
from micromlgen import port
from sklearn.tree import export_text

# LDR: 0-1023 (düşük=karanlık), LM35: 0-500 (0-50°C)

X = np.array([
    [100],
    [80],
    [50],
    [120],   # gece (karanlık, serin)

    [900],
    [850],
    [950],
    [700], # gündüz (aydınlık, sıcak)
])

y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

clf = DecisionTreeClassifier(max_depth=20)
clf.fit(X, y)

# C++ koduna dönüştür
c_code = port(clf)
with open("model.h", "w") as f:
    f.write(c_code)

print("model.h oluşturuldu!")


print(export_text(clf, feature_names=['x0','x1','x2']))

