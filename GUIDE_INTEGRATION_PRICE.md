# Guide d’intégration – Price Detection dans le CRM

But : afficher, sur une fiche produit (ordinateur portable), un **prix indicatif HT en euros**.
Architecture : **Next.js (Vercel) → API Python → Neon (PostgreSQL)**.
Le modèle (XGBoost, Python) ne peut pas tourner dans une API Route JavaScript.

## Étape 1 – Installer et vérifier

Python 3.12, à la racine du dépôt :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

Résultat attendu : `12 passed`. Aucun réentraînement n’est nécessaire.

## Étape 2 – Comprendre les données

Colonnes de `data/dataset_2026.csv` :

| Colonne | Utilisation | Le CRM doit l’envoyer ? |
|---|---|---|
| `CPU` | caractéristique du modèle | **oui** |
| `GPU` | caractéristique du modèle | **oui** |
| `État` | `Neuf` ou `Reconditionné` (champ API : `Etat`, sans accent) | **oui** |
| `Date de sortie ou de collecte du prix` | seul le mois est utilisé (`Mois`) | **oui**, le mois |
| `Score CPU`, `Cœurs`, `Threads`, `TDP (W)`, `Cache (MB)` | déduits du CPU | non |
| `Score GPU`, `VRAM (GB)` | déduits du GPU | non |
| `ID_Modèle`, `Modèle` | non utilisés | non |
| `Canal de vente`, `Vendeur`, `Pays`, `Garantie (mois)` | non utilisés | non |
| `Prix (€)` | prix TTC, valeur à prédire | **jamais** |
| `TVA (%)` | a servi à calculer le prix HT d’entraînement | non |

La marque, la RAM, le stockage et l’écran n’influencent pas l’estimation (RAM, stockage et écran ne sont pas dans les données).
Le dataset sert à l’entraînement : **ne l’importez pas comme catalogue de produits** du CRM.

## Étape 3 – Valeurs acceptées

Les textes doivent être **exactement** identiques (casse et espaces compris).

CPU :

- `AMD Ryzen 5 7640U`
- `AMD Ryzen 7 7840HS`
- `AMD Ryzen 9 7940HS`
- `Apple M3`
- `Intel Core i3-1315U`
- `Intel Core i5-13420H`
- `Intel Core i7-13700H`
- `Intel Core i9-13900H`

Couples CPU/GPU acceptés :

| CPU | GPU possibles |
|---|---|
| `AMD Ryzen 5 7640U` | `AMD Radeon 780M`, `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop` |
| `AMD Ryzen 7 7840HS` | `AMD Radeon 780M`, `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop`, `NVIDIA RTX 4070 Laptop`, `NVIDIA RTX 4080 Laptop`, `NVIDIA RTX 4090 Laptop` |
| `AMD Ryzen 9 7940HS` | `AMD Radeon 780M`, `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop`, `NVIDIA RTX 4070 Laptop`, `NVIDIA RTX 4080 Laptop`, `NVIDIA RTX 4090 Laptop` |
| `Apple M3` | `Apple M3 GPU (10 cœurs)` |
| `Intel Core i3-1315U` | `Intel Iris Xe` |
| `Intel Core i5-13420H` | `Intel Iris Xe`, `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop` |
| `Intel Core i7-13700H` | `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop`, `NVIDIA RTX 4070 Laptop`, `NVIDIA RTX 4080 Laptop`, `NVIDIA RTX 4090 Laptop` |
| `Intel Core i9-13900H` | `NVIDIA RTX 3050 Laptop`, `NVIDIA RTX 4060 Laptop`, `NVIDIA RTX 4070 Laptop`, `NVIDIA RTX 4080 Laptop`, `NVIDIA RTX 4090 Laptop` |

Tout autre couple est refusé. Dans l’interface, utilisez des **listes déroulantes** alimentées par `/catalogue`, jamais un champ libre. Si les produits existants ont des libellés différents (par exemple « i5 13420H »), créez une table de correspondance et faites-la valider : ne devinez pas.

## Étape 4 – Format d’une demande

```json
[{"id": "P1", "CPU": "Intel Core i5-13420H", "GPU": "Intel Iris Xe", "Etat": "Neuf", "Mois": 11}]
```

- `id` : identifiant du produit (recommandé).
- `Mois` : entier de 1 à 12, **pas** une chaîne. Il vient du champ « Date de sortie ou de collecte du prix ».
- N’ajoutez aucun autre champ : la demande serait refusée.

Réponse :

```json
[{"id": "P1", "statut": "ok", "prix_ht_eur": 916.15, "motif": null}]
```

Si `statut` vaut `refuse`, affichez « Estimation indisponible » et le `motif`. N’affichez jamais 0 €.

## Étape 5 – Créer l’API

Créez `api.py` à la racine :

```python
import os

from fastapi import Depends, FastAPI, Header, HTTPException

from src.predict import load_catalog, predict

app = FastAPI()


def check_key(x_api_key: str = Header(default="")):
    key = os.environ.get("API_KEY")
    if not key or x_api_key != key:
        raise HTTPException(401, "Clé invalide")


@app.get("/catalogue", dependencies=[Depends(check_key)])
def catalogue():
    data = load_catalog()
    return {"couples": data["couples"], "cpu": data["cpu"], "gpu": data["gpu"],
            "etats": ["Neuf", "Reconditionné"]}


@app.post("/predict", dependencies=[Depends(check_key)])
def estimate(items: list[dict]):
    if not 1 <= len(items) <= 100:
        raise HTTPException(400, "Envoyez entre 1 et 100 demandes")
    return predict(items)
```

Test local :

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
$env:API_KEY="une-cle-longue-et-secrete"
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```

Ouvrez `http://127.0.0.1:8000/docs`.

## Étape 6 – Déployer l’API

Déployez `api.py`, `src/`, `configs/catalogue.json`, `resultats_modele_cv_pipeline/meilleur_modele.joblib`, avec ce `requirements.txt` **réservé au déploiement** (ne remplacez pas celui du projet) :

```text
numpy==2.5.5
pandas==3.1.1
scikit-learn==1.9.1
joblib==1.6.0
xgboost-cpu==3.4.1
fastapi
uvicorn
```

Ajoutez `API_KEY` dans les variables d’environnement. Sur Vercel (runtime Python), **faites d’abord un essai de déploiement** ; en cas d’échec, hébergez l’API sur Render ou Railway.

## Étape 7 – Base Neon

L’API n’a pas besoin de la base. Neon conserve les produits et les estimations. Adaptez les noms à votre table de produits existante.

```sql
CREATE TABLE laptop_specs (
  product_id TEXT PRIMARY KEY,
  modele TEXT NOT NULL,
  date_prix DATE NOT NULL,
  cpu TEXT NOT NULL,
  gpu TEXT NOT NULL,
  canal TEXT NOT NULL,
  vendeur TEXT NOT NULL,
  pays TEXT NOT NULL,
  tva NUMERIC(5,2) NOT NULL,
  etat TEXT NOT NULL CHECK (etat IN ('Neuf', 'Reconditionné')),
  garantie_mois INT NOT NULL
);

CREATE TABLE price_estimates (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  product_id TEXT NOT NULL REFERENCES laptop_specs(product_id),
  cpu TEXT NOT NULL,
  gpu TEXT NOT NULL,
  etat TEXT NOT NULL,
  mois INT NOT NULL,
  statut TEXT NOT NULL,
  prix_ht_eur NUMERIC(10,2),
  motif TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

On recopie les caractéristiques dans `price_estimates` pour savoir sur quoi chaque prix a été calculé.

## Étape 8 – Connecter Next.js

```bash
npm install @neondatabase/serverless
```

Variables côté serveur : `ML_API_URL`, `API_KEY`, `DATABASE_URL`.

`app/api/price/[productId]/route.ts` :

```ts
import { neon } from "@neondatabase/serverless";

export async function POST(
  _request: Request,
  { params }: { params: Promise<{ productId: string }> },
) {
  // Vérifiez ici que l'utilisateur est connecté et autorisé.
  const { productId } = await params;
  const sql = neon(process.env.DATABASE_URL!);
  const [spec] = await sql`SELECT * FROM laptop_specs WHERE product_id = ${productId}`;
  if (!spec) return Response.json({ error: "Caractéristiques absentes" }, { status: 404 });

  const mois = new Date(spec.date_prix).getMonth() + 1;
  const response = await fetch(`${process.env.ML_API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-api-key": process.env.API_KEY! },
    body: JSON.stringify([
      { id: productId, CPU: spec.cpu, GPU: spec.gpu, Etat: spec.etat, Mois: mois },
    ]),
  });
  if (!response.ok) return Response.json({ error: "Service indisponible" }, { status: 502 });

  const [result] = await response.json();
  await sql`
    INSERT INTO price_estimates
      (product_id, cpu, gpu, etat, mois, statut, prix_ht_eur, motif)
    VALUES (${productId}, ${spec.cpu}, ${spec.gpu}, ${spec.etat}, ${mois},
            ${result.statut}, ${result.prix_ht_eur}, ${result.motif})`;
  return Response.json(result);
}
```

## Étape 9 – Interface

1. **Formulaire produit** : listes CPU, puis GPU (seulement ceux du couple), puis état. Chargez `/catalogue` côté serveur et enregistrez dans `laptop_specs`.
2. **Fiche produit** : bouton « Estimer le prix », qui appelle `POST /api/price/{productId}`.
3. **Affichage** : « Prix indicatif : 916,15 € HT », avec la date de l’estimation.
4. **Décision humaine** : l’estimation ne doit pas remplacer automatiquement le prix de vente.

Si vous affichez un TTC, calculez `HT × (1 + TVA/100)` avec le taux fourni par le CRM, et ne convertissez pas la devise sans taux à jour.

## Formulaire complet à afficher dans l’interface

La fiche produit peut montrer toutes les caractéristiques. Elles ont trois rôles différents.

| Champ du formulaire | Saisie | Effet sur le prix |
|---|---|---|
| CPU | liste déroulante | **oui** |
| GPU | liste déroulante (selon le CPU) | **oui** |
| État | liste Neuf / Reconditionné | **oui** |
| Date de sortie ou de collecte du prix | date ; seul le mois est envoyé au modèle | oui (le mois) |
| Score CPU, Cœurs, Threads, TDP, Cache | **remplis automatiquement**, lecture seule | oui, via le CPU |
| Score GPU, VRAM | **remplis automatiquement**, lecture seule | oui, via le GPU |
| ID et nom du modèle | texte | non |
| Canal de vente, Vendeur, Pays, Garantie | liste ou nombre | non |
| TVA (%) | nombre | non (sert seulement à afficher un TTC) |
| Prix de vente TTC | saisi par le vendeur, comparé à l’estimation | non, **jamais envoyé au modèle** |

- Les valeurs automatiques viennent de `/catalogue` : `cpu[nomDuCPU]` et `gpu[nomDuGPU]`.
- Placez les champs sans effet dans un bloc « Informations commerciales (n’influencent pas l’estimation) ».
- **N’envoyez à `/predict` que `id`, `CPU`, `GPU`, `Etat` et `Mois`.** Un champ commercial ajouté à la demande la fait refuser.
- Enregistrez les champs commerciaux dans la table des produits du CRM.

## Code du formulaire (16 champs)

Le formulaire enregistre le produit, puis appelle la route de l’étape 8. La spécification technique se remplit seule quand on choisit le CPU et le GPU.

`app/api/catalogue/route.ts` :

```ts
export async function GET() {
  // Vérifiez ici que l'utilisateur est connecté.
  const response = await fetch(`${process.env.ML_API_URL}/catalogue`, {
    headers: { "x-api-key": process.env.API_KEY! },
    cache: "no-store",
  });
  return Response.json(await response.json(), { status: response.status });
}
```

`app/api/products/route.ts` :

```ts
import { neon } from "@neondatabase/serverless";

export async function POST(request: Request) {
  // Vérifiez ici que l'utilisateur est connecté et autorisé.
  const p = await request.json();
  const sql = neon(process.env.DATABASE_URL!);
  const id = crypto.randomUUID();
  await sql`
    INSERT INTO laptop_specs
      (product_id, modele, date_prix, cpu, gpu, canal, vendeur, pays, tva, etat, garantie_mois)
    VALUES (${id}, ${p.modele}, ${p.date_prix}, ${p.cpu}, ${p.gpu}, ${p.canal},
            ${p.vendeur}, ${p.pays}, ${p.tva}, ${p.etat}, ${p.garantie_mois})`;
  return Response.json({ id });
}
```

`app/produits/nouveau/page.tsx` :

```tsx
"use client";

import { FormEvent, useEffect, useState } from "react";

const CANAUX = ["Boutique officielle", "E-commerce", "Grossiste B2B", "Marketplace", "Reconditionneur"];
const VENDEURS = ["ALSO", "Amazon", "Apple Store", "Back Market", "Best Buy", "Cdiscount", "Darty", "Dell.com", "Fnac", "HP.com", "Ingram Micro", "LaptopService", "Lenovo.com", "MediaMarkt", "Rakuten", "Recommerce", "Tech Data", "eBay"];
const PAYS = ["Algérie", "Allemagne", "Belgique", "Canada", "Espagne", "France", "Italie", "Japon", "Maroc", "Pays-Bas", "Portugal", "Royaume-Uni", "Suisse", "Tunisie", "États-Unis"];

type Specs = Record<string, Record<string, number>>;
type Catalogue = { couples: [string, string][]; cpu: Specs; gpu: Specs; etats: string[] };

function Choix(props: {
  label: string; value: string; options: string[]; onChange: (v: string) => void;
}) {
  return (
    <label>
      {props.label}
      <select required value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        <option value="">Choisir</option>
        {props.options.map((o) => <option key={o}>{o}</option>)}
      </select>
    </label>
  );
}

function Saisie(props: {
  label: string; type: string; value: string; onChange: (v: string) => void;
}) {
  return (
    <label>
      {props.label}
      <input required type={props.type} min={0} value={props.value}
        onChange={(e) => props.onChange(e.target.value)} />
    </label>
  );
}

function Auto({ label, value }: { label: string; value?: number }) {
  return (
    <label>
      {label}
      <input readOnly value={value ?? ""} />
    </label>
  );
}

export default function NouveauProduit() {
  const [catalogue, setCatalogue] = useState<Catalogue | null>(null);
  const [f, setF] = useState({
    modele: "", date_prix: "", cpu: "", gpu: "", canal: "", vendeur: "",
    pays: "", tva: "", etat: "", garantie_mois: "",
  });
  const [message, setMessage] = useState("");
  const set = (name: keyof typeof f) => (value: string) => {
    setMessage("");
    setF((old) => ({ ...old, [name]: value, ...(name === "cpu" ? { gpu: "" } : {}) }));
  };

  useEffect(() => {
    fetch("/api/catalogue")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then(setCatalogue)
      .catch(() => setMessage("Catalogue indisponible"));
  }, []);

  if (!catalogue) return <p>{message || "Chargement…"}</p>;

  const cpu = catalogue.cpu[f.cpu];
  const gpu = catalogue.gpu[f.gpu];
  const gpus = catalogue.couples.filter(([c]) => c === f.cpu).map(([, g]) => g);

  async function estimer(event: FormEvent) {
    event.preventDefault();
    setMessage("Calcul en cours…");
    try {
      const saved = await fetch("/api/products", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(f),
      });
      if (!saved.ok) throw new Error();
      const { id } = await saved.json();
      const response = await fetch(`/api/price/${id}`, { method: "POST" });
      if (!response.ok) throw new Error();
      const result = await response.json();
      setMessage(result.statut === "ok"
        ? `Prix indicatif : ${result.prix_ht_eur.toFixed(2)} € HT`
        : `Estimation indisponible : ${result.motif}`);
    } catch {
      setMessage("Service indisponible");
    }
  }

  return (
    <form onSubmit={estimer} style={{ display: "grid", gap: 8, maxWidth: 420 }}>
      <Saisie label="Modèle" type="text" value={f.modele} onChange={set("modele")} />
      <Saisie label="Date de sortie ou de collecte du prix" type="date"
        value={f.date_prix} onChange={set("date_prix")} />
      <Choix label="CPU" value={f.cpu} options={Object.keys(catalogue.cpu)} onChange={set("cpu")} />
      <Auto label="Score CPU" value={cpu?.["Score CPU"]} />
      <Auto label="Cœurs" value={cpu?.["Cœurs"]} />
      <Auto label="Threads" value={cpu?.["Threads"]} />
      <Auto label="TDP (W)" value={cpu?.["TDP (W)"]} />
      <Auto label="Cache (MB)" value={cpu?.["Cache (MB)"]} />
      <Choix label="GPU" value={f.gpu} options={gpus} onChange={set("gpu")} />
      <Auto label="Score GPU" value={gpu?.["Score GPU"]} />
      <Auto label="VRAM (GB)" value={gpu?.["VRAM (GB)"]} />
      <Choix label="Canal de vente" value={f.canal} options={CANAUX} onChange={set("canal")} />
      <Choix label="Vendeur" value={f.vendeur} options={VENDEURS} onChange={set("vendeur")} />
      <Choix label="Pays" value={f.pays} options={PAYS} onChange={set("pays")} />
      <Saisie label="TVA (%)" type="number" value={f.tva} onChange={set("tva")} />
      <Choix label="État" value={f.etat} options={catalogue.etats} onChange={set("etat")} />
      <Saisie label="Garantie (mois)" type="number" value={f.garantie_mois}
        onChange={set("garantie_mois")} />
      <button type="submit">Estimer le prix</button>
      <p role="status">{message}</p>
    </form>
  );
}
```

## Étape 10 – Vérifications

- [ ] L’exemple de l’étape 4 donne 916,15 € HT.
- [ ] Un CPU inconnu donne `refuse`, sans prix.
- [ ] Une mauvaise clé donne une erreur 401.
- [ ] L’estimation est enregistrée dans `price_estimates`.

## Limites à expliquer aux utilisateurs

- Erreur moyenne de 56,84 € HT sur le test (couples CPU/GPU déjà vus). Ce n’est pas une erreur maximale.
- Les données semblent synthétiques : la précision sur de vrais prix n’est pas établie.
- Les données portent sur 2026. Le modèle ne reçoit pas l’année et ne suit pas l’évolution des prix après 2026.
- Un nouveau CPU ou GPU demande de nouvelles données et un nouvel entraînement : ne l’ajoutez pas à la main au catalogue.
