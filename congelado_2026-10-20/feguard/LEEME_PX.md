# LTI-FeGuard con la PX (20 oct 2026)
- feguard_*.pxl: el modelo v0.2 de Josh traducido a PXL SIN cambiar ecuaciones (comprobado: diferencia 6e-16 con lti_feguard_model.py).
- Parametros al azar en los mismos 7 rangos que sensitivity(); los demas fijos como en Params().
- par.py: los MISMOS 20 000 pacientes virtuales para las 6 opciones (sin tratamiento + 5 candidatas), tol 1e-6, todos DENTRO.
- resultado_feguard_px.txt: cuanto baja el hierro del higado / depositos / total al ano frente a no tratar.
AVISO (del propio modelo): parametros ilustrativos, no calibrados con pacientes. No sirve para diagnostico ni tratamiento.
