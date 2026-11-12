"""La chaine complete, etape par etape : des donnees recues au fichier au format Fiqual.

Chaque etape garde son resultat sur le stockage (resultats/LSNN/<etape>/) avec un manifeste.json
(entrees et leur signature, reglages, comptes, controles, version du code). Une etape deja faite,
dont les entrees n'ont pas change, n'est pas refaite. Les fichiers recus ne sont jamais modifies.
"""
