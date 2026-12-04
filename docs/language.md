# Lire un programme LISA

[La tête d’attention causale](../examples/attention.lisa) reçoit un vecteur de
huit composantes par token et produit deux composantes par position. Elle utilise
trois matrices FP32 indépendantes de la séquence. Les lignes de chaque matrice
correspondent aux composantes de sortie de sa projection.

## Syntaxe v0.1

Une déclaration ou une règle tient sur une ligne. Le texte après `#` est un
commentaire. Les identifiants sont sensibles à la casse. Les déclarations sont
résolues sur l’ensemble du fichier.

```ebnf
declaration = ("input" | "param" | "port" | "output") name ":" type
            | "state" name ":" type "=" "empty" ;
type        = "f32" "[" dim [ "," dim ] "]" ;
dim         = positive_integer | "t" | "t+1" ;
rule        = "on" binding { "," binding } "emit" name "(" tick "," expr ")" ;
binding     = name "(" "t" "," name ")" ;
tick        = "t" | "next(t)" ;
expr        = name | name "(" name { "," name } ")" ;
name        = (letter | "_") { letter | digit | "_" } ;
```

Le type décrit un vecteur ou une matrice. La dernière dimension doit être
strictement positive, y compris au premier token. Une matrice peut commencer avec
zéro ligne. Le programme déclare une entrée de flux et au moins une sortie. Les paramètres
ont une forme fixe. Chaque état est un cache vide de forme initiale `[0,D]`,
déclaré `f32[t,D] = empty`. Une règle produit un seul port. Chaque port interne
ou de sortie a un producteur au temps courant. Chaque état a un producteur à
`next(t)`. Un cycle de règles au même instant est invalide.

Une règle lie ses arguments par leurs noms locaux. Elle devient admissible quand
tous ses ports ont publié une valeur pour la même inférence et le même `t`.
Un événement reste utilisable par plusieurs règles. Le noyau peut proposer la
même règle pour deux tokens différents et ne la lance qu’une fois par position.
Un doublon identique ne réactive rien. Une valeur contradictoire pour un même
port, une même inférence et un même instant est une erreur.

La publication à `next(t)` transmet la valeur à la position suivante. Un alias
tel que `emit keys(next(t), ks)` propage la référence au cache déjà construit.
Les positions ouvertes au travail sont celles admises par la fenêtre du noyau.
Après `end(run,N)`, les règles traitent uniquement les positions de 0 à N−1. Le
dernier cache se trouve à N. Une séquence vide dispose déjà de ses caches finaux.

| Primitive | Entrées | Sortie |
|---|---|---|
| `linear(x,W)` | vecteur `[D]`, poids `[H,D]` | `W x` de forme `[H]` |
| `append(cache,row)` | `[T,D]`, `[D]` | `[T+1,D]`, anciennes lignes puis nouvelle ligne |
| `scaled_dot(q,K)` | `[H]`, `[T,H]` | `K q / sqrt(H)` de forme `[T]` |
| `softmax(scores)` | `[T]` | probabilités sur les T positions |
| `weighted_sum(p,V)` | `[T]`, `[T,D]` | `p V` de forme `[D]` |
| `rms_norm(x,g)` | deux vecteurs de même longueur `D` | `y[i] = g[i] * x[i] / sqrt(sum(x[j]²)/D + 1e-5)` |
| `concat(a,b)` | vecteurs de longueurs statiques `M`, `N` | les composantes de `a` puis de `b`, de forme `[M+N]` |
| `add(a,b)`, `mul(a,b)` | deux tenseurs de même forme | somme ou produit terme à terme, de la même forme |
| `silu(x)` | vecteur `[D]` | `x[i] / (1 + exp(-x[i]))`, de forme `[D]` |

## Composants v0.2

Un composant déclare une entrée de flux, une sortie, ses paramètres et, si nécessaire,
des ports et états locaux. Son corps peut instancier d’autres composants du même fichier.
Le compilateur connaît toutes les définitions avant de développer les instances.
Il résout les noms dans les définitions et vérifie les signatures des primitives,
les formes concrètes et les cycles événementiels sur le graphe effectivement développé.

```lisa
component Scale<D>
  input x: f32[D]
  param gain: f32[D]
  output y: f32[D]
  on x(t,a) emit y(t,mul(a,gain))
end

component Pair<V>
  input x: f32[V]
  param first: f32[V]
  param second: f32[V]
  port a: f32[V]
  port b: f32[V]
  output joined: f32[2*V]
  instance left = Scale<V>(x=x,gain=first) -> a
  instance right = Scale<V>(x=x,gain=second) -> b
  on a(t,u), b(t,v) emit joined(t,concat(u,v))
end

input token: f32[2]
param a: f32[2]
param b: f32[2]
output out: f32[4]
instance pair = Pair<2>(x=token,first=a,second=b) -> out
```

Les arguments entre chevrons sont positionnels. Au sommet, on fournit des entiers
strictement positifs. Dans un corps, une dimension fixe peut aussi prendre la
valeur d’un symbole formel ou du produit d’un entier positif par ce symbole,
comme `2*V`. Les formes temporelles `t` et `t+1` conservent leur sens dans les
types. Un composant sans dimensions omet les chevrons à la définition et à l’appel.

Les raccordements entre parenthèses sont nommés. Chaque entrée ou paramètre
formel reçoit exactement un nom du contexte appelant, de la forme requise.
Le flux vient d’un port événementiel et chaque paramètre vient d’un paramètre.
Deux instances peuvent partager le même paramètre. À droite de `->`, la cible
est un `port` ou un `output` déjà déclaré dans le contexte appelant. La règle qui
écrit la sortie du composant produit directement cette cible. Les états et ports
privés sont qualifiés par le chemin d’instance. Deux instances distinctes ont
chacune leur graine pour chaque état, à chaque inférence.

Le développement conserve l’ordre source des règles et insère le corps à la
ligne de l’instance. L’ordre de lancement reste déterminé par les dépendances
et les décisions du pilote. Le noyau reçoit les règles primitives, les formes
et les graines du graphe développé. Une règle exportée conserve son nom local,
son composant, son chemin d’instance et le numéro de ligne de sa définition.
Les appels récursifs, les producteurs multiples et les cycles au temps courant
sont rejetés à la compilation. Une arête d’état vers `next(t)` permet la
récurrence entre deux positions.

### Trace de Pair sur un token

Avec `token(0) = [2,3]`, `a = [1,2]` et `b = [4,1]`, les trois calculs
suivants suffisent. Le tableau choisit une fin de `right` avant `left`.

| Événement | Conséquence vérifiable |
|---|---|
| Le noyau admet `token(0)`. | Les deux multiplications ciblant `pair.a` et `pair.b` deviennent admissibles. |
| La règle `y` de `pair.right` termine. | `pair.b(0) = [8,3]`. La concaténation attend encore `pair.a(0)`. |
| La règle `y` de `pair.left` termine. | `pair.a(0) = [2,6]`. Les deux arguments de `concat` sont présents. |
| La règle `joined` de `pair` termine. | `out(0) = [2,6,8,3]`. Le premier argument vient de `pair.a`, même si son résultat est arrivé en second. |

Le programme contient trois règles et exécute trois tâches pour ce token.
Le test des composants rejoue les deux ordres de fin des multiplications.

## Trace à la main sur deux tokens

Prenons les tokens `x₀=e₀`, `x₁=e₁` dans ℝ⁸. Les colonnes de `Wq` et
`Wk` sont toutes nulles. Les deux premières colonnes de `Wv` valent
respectivement `[2,4]` et `[6,8]`, toutes les autres sont nulles. Voici un
ordre possible de publication.

| Position | Événements et dépendances | Valeur ou forme vérifiable |
|---|---|---|
| 0 | L’arrivée de `token(0)` rend les projections Q, K et V admissibles. Les graines `keys(0)` et `values(0)` sont déjà publiées. | Q, K ont forme `[3]` ; V a forme `[2]` |
| 0 | K et sa graine produisent `prefix_k(0)`. Dès que Q arrive, les scores puis le softmax peuvent finir, même si V est encore en cours. L’alias publie aussi `keys(1)`. | clés `[1,3]`, scores `[0]`, poids `[1]` |
| 0 | V et sa graine produisent `prefix_v(0)` puis `values(1)`. Les poids et le préfixe de valeurs rendent la sortie admissible. | valeurs `[[2,4]]`, sortie `[2,4]` |
| 1 | Les trois projections de `token(1)` peuvent démarrer dès son admission. Les deux ajouts attendent chacun leur propre cache hérité. | clés `[2,3]`, valeurs `[[2,4],[6,8]]` |
| 1 | Q et les deux clés donnent deux scores nuls. Le softmax donne un poids égal à chaque valeur. | poids `[0.5,0.5]`, sortie `[4,6]` |
| fin | `end(run,2)` peut arriver avant le dernier résultat. Le noyau attend les deux sorties et les caches `keys(2)`, `values(2)`. | caches finaux `[2,3]`, `[2,2]` |

Finir la projection V avant Q change les activations disponibles et conserve
ces deux sorties. Modifier `x₁` conserve `output(0)`, dont le préfixe contient
seulement la ligne calculée à partir de `x₀`.
