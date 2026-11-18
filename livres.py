import pandas as pd

df = pd.read_csv("fichierscsv/livres.csv")
#voir les colonnes :
#print(df.columns)

#vérifier le type de chaque colonnes
#print(df["work_id"].dtype)#str
#print(df["titre"].dtype)#str
#print(df["sous_titre"].dtype)#str
#print(df["annee_premiere_publication"].dtype)#float64

#print(df["resume"].dtype)#str
#print(df["cover_id"].dtype)#float64
#print(df["nb_editions"].dtype)#int64
#print(df["nb_pages_median"].dtype)#float64
#print(df["langues"].dtype)#str

#print(df["disponible_fr"].dtype)#int64
#print(df["isbn13"].dtype)#str
#print(df["isbn13_fr"].dtype)#str
#print(df["nb_veut_lire"].dtype)#int64
#print(df["nb_en_cours"].dtype)#int64

#print(df["nb_deja_lu"].dtype)#int64
#print(df["nb_lecteurs"].dtype)#int64
#print(df["nb_notes"].dtype)#int64
#print(df["note_moyenne"].dtype)#float64

df.head()

