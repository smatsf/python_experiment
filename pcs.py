import py3Dmol
v=py3Dmol.view(450,350)
v.addModel("""8
polymer
C 0 0 0
C 1.5 0 0
C 3.0 0 0
C 4.5 0 0
H 0 -1 0
H 1.5 1 0
H 3 -1 0
H 4 1 0
""","xyz")
v.setStyle({'stick':{},'sphere':{'scale':0.3}})
v.zoomTo()
v.spin(True)
v.show()