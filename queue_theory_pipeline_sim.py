#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=====================================================================================
 SIMULATEUR ET ANALYSE THEORIQUE DE FILES D'ATTENTE POUR UN PIPELINE DE TRAITEMENT
 (modele generique : routeur traitant des messages, ou accelerateur traitant des
  packets de donnees -- adaptable a n'importe quel systeme de traitement en pipeline)
=====================================================================================

MODELE REPRESENTE :

    Arrivees (loi de Poisson, taux lambda)
            |
            v
    [File d'attente d'entree]   (capacite finie ou infinie -> pertes si finie,
            |                     + latence fixe TEMPS_WAIT_ENTRY avant admission)
            v
    [Etage 1] -> [Etage 2] -> ... -> [Etage N]      (pipeline de traitement)
      (chaque etage = 1..c unites de traitement en parallele,
       chacune avec un temps de service + une latence fixe avant traitement)
            |
            v
         SORTIE
            |
            +---- rebouclage probabiliste (proba PROBA_REBOUCLAGE) ---->  vers l'ENTREE
            |
            v
         (sortie definitive)

Flux de type "forward" : un seul point de rebouclage possible, de la sortie du
pipeline vers l'entree, avec une probabilite reglable (0 = flux purement forward).

CE SCRIPT CALCULE ET TRACE :
    - Temps de traitement moyen d'un packet (par etage et total)
    - Temps d'attente moyen dans chaque file (entree + chaque etage du pipeline)
    - Nombre moyen de packets en attente / dans le systeme (loi de Little)
    - Distribution de probabilite du nombre de packets dans le systeme P(n)
    - Courbes classiques Wq(rho) et Lq(rho) (explosion pres de la saturation rho -> 1)
    - Taux d'utilisation (rho) de chaque etage
    - Probabilite de perte si le buffer d'entree est fini
    - Comparaison simulation a evenements discrets (SimPy) vs formules analytiques
      (M/M/1, M/M/1/K, M/M/c avec Erlang C, reseau de Jackson en tandem,
       feedback de Bernoulli pour le rebouclage)

Auteur : genere avec Claude (Anthropic)
=====================================================================================
"""

import math
import random
import numpy as np
import matplotlib.pyplot as plt
import simpy


# #####################################################################################
# =====================================  HEADER  ======================================
#                       TOUS LES PARAMETRES REGLABLES SONT ICI
# #####################################################################################

# ---------------------------------------------------------------------------
# 1) TRAFIC D'ENTREE
# ---------------------------------------------------------------------------
LAMBDA_ARRIVEE = 8.0            # Taux d'arrivee moyen des packets (packets / unite de temps)
LOI_ARRIVEE = "poisson"         # "poisson" (inter-arrivees exponentielles) ou "deterministe"

# ---------------------------------------------------------------------------
# 2) FILE D'ATTENTE D'ENTREE (avant le pipeline)
# ---------------------------------------------------------------------------
CAPACITE_FILE_ENTREE = None     # None = capacite infinie ; sinon entier = taille max du buffer (-> pertes, M/M/1/K)
CAPACITE_FILE_INTER_ETAGE = None  # None = infinie ; sinon entier >= 1 = nb max de packets en attente
                                   # ENTRE chaque etage. Quand plein, le serveur amont se BLOQUE
                                   # (blocking en production) jusqu'a liberation d'une place.
                                   # Ex : 1 = un seul packet en transit autorise entre deux etages.
TEMPS_WAIT_ENTRY = 0.01         # Latence fixe incompressible avant admission dans le pipeline (arbitrage, synchro, etc.)

# ---------------------------------------------------------------------------
# 3) PIPELINE DE TRAITEMENT
# ---------------------------------------------------------------------------
NB_ETAGES_PIPELINE = 4                     # Nombre d'etages du pipeline
TEMPS_TRAITEMENT_PACKET = 0.10             # Temps de traitement moyen TOTAL d'un packet (tous etages confondus), = 1/mu_total
TEMPS_TRAITEMENT_PAR_ETAGE = None          # Liste des temps de service moyens par etage [etage1, etage2, ...]
                                            #   Si None -> TEMPS_TRAITEMENT_PACKET reparti a parts egales sur les etages
LOI_SERVICE = "exponentielle"              # "exponentielle" (files M/M/..) ou "deterministe" (files M/D/..)
TEMPS_WAIT_PIPELINE_ETAGE = None           # Liste des latences fixes AVANT chaque etage (transfert, setup, pipeline fill...)
                                            #   Si None -> 0 pour chaque etage. Ex: [0.005, 0.005, 0.01, 0.0]
NB_SERVEURS_PAR_ETAGE = 1                  # Nombre d'unites de traitement en parallele par etage
                                            #   (entier valable pour tous les etages, ou liste par etage)

# ---------------------------------------------------------------------------
# 4) REBOUCLAGE PROBABILISTE (flux forward, un seul point de rebranchement)
# ---------------------------------------------------------------------------
PROBA_REBOUCLAGE = 0.0          # Probabilite qu'un packet en sortie du pipeline soit renvoye en entree
                                 #   (0 = flux purement forward, pas de rebouclage)
NB_REBOUCLAGE_MAX = None        # Nombre max de rebouclages autorises par packet (None = illimite, borne seulement par la proba)

# ---------------------------------------------------------------------------
# 5) SIMULATION
# ---------------------------------------------------------------------------
DUREE_SIMULATION = 3000.0       # Duree totale simulee (unites de temps)
NB_PACKETS_MAX = None           # Limite optionnelle du nombre de packets generes (None = pas de limite, seule DUREE_SIMULATION compte)
DUREE_WARMUP = 300.0            # Periode de "chauffe" exclue des statistiques (regime transitoire de la simulation)
SEED_ALEATOIRE = 42             # Graine aleatoire (reproductibilite des resultats)

# ---------------------------------------------------------------------------
# 6) PARAMETRES D'ANALYSE / COURBES
# ---------------------------------------------------------------------------
RHO_MIN, RHO_MAX, RHO_STEPS = 0.05, 0.95, 40    # Balayage du taux d'utilisation rho pour les courbes theoriques Wq(rho), Lq(rho)
N_MAX_DISTRIB = 25                              # Nombre max de packets affiches dans la distribution P(n)
FENETRE_TRACE_TEMPORELLE = 150.0                # Largeur de la fenetre temporelle affichee pour la trace n(t)

# #####################################################################################
# ============================  FIN DU HEADER  =======================================
# #####################################################################################


random.seed(SEED_ALEATOIRE)
np.random.seed(SEED_ALEATOIRE)


# #####################################################################################
# ==========================  PARAMETRES DERIVES  ====================================
# #####################################################################################

def _broadcast(param, n, valeur_defaut):
    """Transforme un parametre scalaire ou None en liste de taille n (un par etage)."""
    if param is None:
        return [valeur_defaut] * n
    if isinstance(param, (list, tuple, np.ndarray)):
        if len(param) != n:
            raise ValueError("La liste fournie doit avoir NB_ETAGES_PIPELINE elements")
        return list(param)
    return [param] * n


TEMPS_SERVICE_ETAGES = _broadcast(
    TEMPS_TRAITEMENT_PAR_ETAGE, NB_ETAGES_PIPELINE,
    TEMPS_TRAITEMENT_PACKET / NB_ETAGES_PIPELINE,
)
LATENCE_FIXE_ETAGES = _broadcast(TEMPS_WAIT_PIPELINE_ETAGE, NB_ETAGES_PIPELINE, 0.0)
NB_SERVEURS_ETAGES = _broadcast(NB_SERVEURS_PAR_ETAGE, NB_ETAGES_PIPELINE, 1)

MU_ETAGES = [1.0 / t if t > 0 else float("inf") for t in TEMPS_SERVICE_ETAGES]
MU_TOTAL = 1.0 / sum(TEMPS_SERVICE_ETAGES)              # taux de service global (traitement pur, hors latences fixes)
LATENCE_FIXE_TOTALE = TEMPS_WAIT_ENTRY + sum(LATENCE_FIXE_ETAGES)

if PROBA_REBOUCLAGE >= 1.0:
    raise ValueError("PROBA_REBOUCLAGE doit etre strictement < 1 pour un systeme stable")

# Feedback de Bernoulli : chaque packet subit en moyenne 1/(1-p) passages avant de sortir
# definitivement -> taux d'arrivee EFFECTIF a l'entree du systeme (resultat classique, Takacs)
LAMBDA_EFFECTIF = LAMBDA_ARRIVEE / (1.0 - PROBA_REBOUCLAGE)


# #####################################################################################
# ======================  FORMULES ANALYTIQUES CLASSIQUES  ===========================
# #####################################################################################

def mm1_metrics(lam, mu):
    """File M/M/1 (1 serveur, capacite infinie). Retourne None si le systeme est instable (rho>=1)."""
    rho = lam / mu
    if rho >= 1:
        return None
    return {
        "rho": rho,
        "P0": 1 - rho,
        "L": rho / (1 - rho),
        "Lq": rho ** 2 / (1 - rho),
        "W": 1 / (mu - lam),
        "Wq": rho / (mu - lam),
    }


def mm1_distribution(lam, mu, n_max):
    """Distribution stationnaire P(n) d'une file M/M/1 : loi geometrique."""
    rho = lam / mu
    return np.array([(1 - rho) * rho ** n for n in range(n_max + 1)])


def mm1k_metrics(lam, mu, K):
    """File M/M/1/K (1 serveur, buffer fini de taille K -> pertes possibles)."""
    rho = lam / mu
    if abs(rho - 1.0) < 1e-9:
        p = [1.0 / (K + 1)] * (K + 1)
    else:
        p0 = (1 - rho) / (1 - rho ** (K + 1))
        p = [p0 * rho ** n for n in range(K + 1)]
    p_loss = p[-1]                          # probabilite de perte (buffer plein) = P(n=K)
    lam_eff = lam * (1 - p_loss)
    L = sum(n * p[n] for n in range(K + 1))
    Lq = L - (1 - p[0])
    W = L / lam_eff if lam_eff > 0 else float("nan")
    Wq = Lq / lam_eff if lam_eff > 0 else float("nan")
    return {"rho": rho, "P": p, "P_loss": p_loss, "L": L, "Lq": Lq, "W": W, "Wq": Wq, "lambda_eff": lam_eff}


def erlangC_metrics(c, lam, mu):
    """File M/M/c (c serveurs identiques en parallele). Formule d'Erlang C."""
    a = lam / mu                            # trafic offert, en Erlangs
    rho = a / c
    if rho >= 1:
        return None
    somme = sum(a ** k / math.factorial(k) for k in range(c))
    terme_c = (a ** c / math.factorial(c)) * (1.0 / (1 - rho))
    p0 = 1.0 / (somme + terme_c)
    C = terme_c * p0                        # probabilite d'attente (Erlang C)
    Wq = C / (c * mu - lam)
    W = Wq + 1.0 / mu
    Lq = lam * Wq
    L = lam * W
    return {"rho": rho, "P0": p0, "C_erlangC": C, "L": L, "Lq": Lq, "W": W, "Wq": Wq}


def tandem_distribution(rhos_etages, n_max):
    """
    Distribution theorique du nombre TOTAL de packets dans un reseau de Jackson en tandem.
    Chaque etage etant une file M/M/1 (ou M/M/c) INDEPENDANTE (theoreme de Burke), le nombre
    total = somme des occupations de chaque etage -> distribution = convolution des lois
    geometriques individuelles de chaque etage.
    """
    dist = np.array([1.0])
    for rho in rhos_etages:
        p_stage = (1 - rho) * rho ** np.arange(0, n_max + 1)
        dist = np.convolve(dist, p_stage)
    dist = dist[: n_max + 1]
    return dist


def gamma_pdf(x, k, theta):
    """Densite Gamma(k, theta), utilisee comme reference pour la somme de k temps exponentiels."""
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 1e-12, None)
    return (x ** (k - 1) * np.exp(-x / theta)) / (theta ** k * math.gamma(k))


def stage_metrics(lam, mu, c):
    """Renvoie les metriques d'un etage, en choisissant M/M/1 (c=1) ou M/M/c (c>1)."""
    if c == 1:
        return mm1_metrics(lam, mu)
    return erlangC_metrics(c, lam, mu)


def tandem_jackson_metrics(lam, mus, nb_serveurs):
    """
    Reseau de Jackson en tandem : N files en serie.
    Grace au theoreme de Burke, la sortie d'une file M/M/1 (ou M/M/c) est un processus
    de Poisson de meme taux que l'entree -> chaque etage peut etre analyse independamment.
    """
    stages = []
    for mu, c in zip(mus, nb_serveurs):
        m = stage_metrics(lam, mu, c)
        if m is None:
            return None
        stages.append(m)
    return {
        "stages": stages,
        "W": sum(s["W"] for s in stages),
        "Wq": sum(s["Wq"] for s in stages),
        "L": sum(s["L"] for s in stages),
        "Lq": sum(s["Lq"] for s in stages),
    }


# #####################################################################################
# ====================  SIMULATION A EVENEMENTS DISCRETS (SimPy)  ====================
# #####################################################################################

class Statistiques:
    """Conteneur pour toutes les mesures collectees pendant la simulation."""

    def __init__(self):
        self.temps_attente_entree = []
        self.temps_attente_etage = [[] for _ in range(NB_ETAGES_PIPELINE)]
        self.temps_service_etage = [[] for _ in range(NB_ETAGES_PIPELINE)]
        self.temps_sejour_total = []
        self.nb_rebouclages = []
        self.evenements_n_systeme = []   # liste de (temps, delta) pour reconstruire n(t)
        self.nb_packets_perdus = 0
        self.nb_packets_arrives = 0
        self.nb_packets_sortis = 0


def sample_interarrivee():
    if LOI_ARRIVEE == "poisson":
        return random.expovariate(LAMBDA_ARRIVEE)
    return 1.0 / LAMBDA_ARRIVEE


def sample_service(temps_moyen):
    if temps_moyen <= 0:
        return 0.0
    if LOI_SERVICE == "exponentielle":
        return random.expovariate(1.0 / temps_moyen)
    return temps_moyen


def packet_process(env, pid, entree_buffer, etages, buffers_inter, stats):
    """
    Cycle de vie d'un packet : entree -> pipeline -> (rebouclage ?) -> sortie.

    Modele de blocage inter-etages (blocking en production) :
      Chaque buffer_inter[i] est un simpy.Container de capacite CAPACITE_FILE_INTER_ETAGE.
      Apres avoir fini son service, le serveur i doit DEPOSER le packet dans buffer_inter[i]
      avant de se liberer. Si le container est plein, le serveur i reste bloque jusqu'a
      ce qu'une place se libere (le serveur i+1 vient consommer une place).
      Cela modelise fidelement le blocking en production (ou "blocking after service").
    """
    t_arrivee = env.now
    stats.nb_packets_arrives += 1
    stats.evenements_n_systeme.append((env.now, +1))

    nb_boucles = 0
    while True:
        # ---- File d'attente d'entree (infinie, ou finie avec perte) ----
        if CAPACITE_FILE_ENTREE is not None:
            occupation = entree_buffer.count + len(entree_buffer.queue)
            if occupation >= CAPACITE_FILE_ENTREE:
                stats.nb_packets_perdus += 1
                stats.evenements_n_systeme.append((env.now, -1))
                return  # packet perdu (buffer d'entree plein)

        t_debut_attente = env.now
        with entree_buffer.request() as req:
            yield req
            stats.temps_attente_entree.append(env.now - t_debut_attente)
            yield env.timeout(TEMPS_WAIT_ENTRY)

        # ---- Traversee sequentielle du pipeline avec blocage inter-etages ----
        # Modele "blocking after service" (BAS) :
        #   1. Le serveur i prend sa ressource (attente si serveur occupe)
        #   2. Il consomme une place dans le buffer amont buffer_inter[i-1]
        #      (signifie que la place libree permet au serveur i-1 d'y deposer
        #       un nouveau packet -> deblocage eventuel du serveur i-1)
        #   3. Il effectue son service
        #   4. Il tente de deposer dans buffer_inter[i] AVANT de se liberer.
        #      Si buffer_inter[i] est plein -> BLOCAGE du serveur i jusqu'a
        #      ce que le serveur i+1 vienne consommer une place (step 2 de i+1).
        for i, etage in enumerate(etages):
            t_debut = env.now
            with etage.request() as req:
                yield req
                stats.temps_attente_etage[i].append(env.now - t_debut)

                # -- Consommer la place dans le buffer amont (libere le serveur i-1) --
                if i > 0 and buffers_inter is not None:
                    yield buffers_inter[i - 1].get(1)

                # -- Service --
                yield env.timeout(LATENCE_FIXE_ETAGES[i])
                d_service = sample_service(TEMPS_SERVICE_ETAGES[i])
                yield env.timeout(d_service)
                stats.temps_service_etage[i].append(d_service)

                # -- Depot dans buffer aval AVANT liberation du serveur i -> BLOCAGE si plein --
                if i < NB_ETAGES_PIPELINE - 1 and buffers_inter is not None:
                    yield buffers_inter[i].put(1)
                # Le with se termine ici : serveur i libere APRES le put() reussi

        # ---- Rebouclage probabiliste (sortie pipeline -> entree) ----
        peut_reboucler = (NB_REBOUCLAGE_MAX is None) or (nb_boucles < NB_REBOUCLAGE_MAX)
        if peut_reboucler and (random.random() < PROBA_REBOUCLAGE):
            nb_boucles += 1
            continue
        else:
            break

    stats.nb_rebouclages.append(nb_boucles)
    stats.temps_sejour_total.append(env.now - t_arrivee)
    stats.nb_packets_sortis += 1
    stats.evenements_n_systeme.append((env.now, -1))


def source_arrivees(env, entree_buffer, etages, buffers_inter, stats):
    pid = 0
    while True:
        if NB_PACKETS_MAX is not None and pid >= NB_PACKETS_MAX:
            return
        yield env.timeout(sample_interarrivee())
        pid += 1
        env.process(packet_process(env, pid, entree_buffer, etages, buffers_inter, stats))


def lancer_simulation():
    env = simpy.Environment()

    # File d'entree : infinie (None) ou bornee avec pertes
    capacite_entree = CAPACITE_FILE_ENTREE if CAPACITE_FILE_ENTREE else 10 ** 9
    entree_buffer = simpy.Resource(env, capacity=max(capacite_entree, 1))

    # Serveurs de chaque etage
    etages = [simpy.Resource(env, capacity=NB_SERVEURS_ETAGES[i]) for i in range(NB_ETAGES_PIPELINE)]

    # Buffers inter-etages avec blocage (NB_ETAGES - 1 buffers)
    # simpy.Container(env, capacity=K, init=K) : demarre plein -> put() bloque si plein,
    # get() bloque si vide. On demarre a 0 (vide) : les serveurs amont deposent, les
    # serveurs aval consomment.
    if CAPACITE_FILE_INTER_ETAGE is not None:
        buffers_inter = [
            simpy.Container(env, capacity=CAPACITE_FILE_INTER_ETAGE, init=0)
            for _ in range(NB_ETAGES_PIPELINE - 1)
        ]
    else:
        buffers_inter = None  # files inter-etages infinies -> pas de blocage

    stats = Statistiques()
    env.process(source_arrivees(env, entree_buffer, etages, buffers_inter, stats))
    env.run(until=DUREE_SIMULATION)
    return stats


# #####################################################################################
# =========================  ANALYSE DES RESULTATS  ==================================
# #####################################################################################

def analyser_n_systeme(stats):
    """Reconstruit la fonction en escalier n(t) et sa distribution de probabilite temporelle P(n)."""
    evenements = sorted(stats.evenements_n_systeme, key=lambda e: e[0])
    temps, n_valeurs = [], []
    n = 0
    for t, delta in evenements:
        temps.append(t)
        n += delta
        n_valeurs.append(n)
    temps = np.array(temps)
    n_valeurs = np.array(n_valeurs)

    # P(n) = fraction du temps passe dans l'etat n (methode PASTA/temps-passe)
    # On reconstruit la fonction en escalier complete, PUIS on filtre apres warmup
    # pour eviter les bords tronques qui faussent le calcul des durees.
    distrib_prob = {}
    L_empirique = 0.0
    if len(temps) > 1:
        duree_totale = DUREE_SIMULATION - DUREE_WARMUP
        # Paires (t_debut, t_fin, n_pendant_cet_intervalle)
        t_arr = np.array(temps, dtype=float)
        n_arr = np.array(n_valeurs, dtype=int)
        t_fin_arr = np.append(t_arr[1:], DUREE_SIMULATION)
        # Filtrer les intervalles qui chevauchent [WARMUP, DUREE_SIMULATION]
        debut_clip = np.maximum(t_arr, DUREE_WARMUP)
        fin_clip   = np.minimum(t_fin_arr, DUREE_SIMULATION)
        durees_clip = np.maximum(fin_clip - debut_clip, 0.0)
        cumul = {}
        for n_val, d in zip(n_arr, durees_clip):
            if d > 0:
                cumul[n_val] = cumul.get(n_val, 0.0) + d
        if duree_totale > 0:
            distrib_prob = {k: v / duree_totale for k, v in cumul.items()}
            L_empirique = float(sum(k * v for k, v in distrib_prob.items()))

    masque = temps >= DUREE_WARMUP
    temps_sp = temps[masque]
    n_sp = n_valeurs[masque]

    return {"temps": temps, "n_valeurs": n_valeurs, "L_empirique": L_empirique, "distrib_prob": distrib_prob}


def moyenne(liste):
    return float(np.mean(liste)) if len(liste) > 0 else 0.0


# #####################################################################################
# ===================================  MAIN  ==========================================
# #####################################################################################

def main():
    print("=" * 88)
    print(" SIMULATION D'UN PIPELINE DE TRAITEMENT AVEC FILE D'ATTENTE ET REBOUCLAGE")
    print("=" * 88)

    # -------------------- Simulation --------------------
    stats = lancer_simulation()
    analyse = analyser_n_systeme(stats)

    # -------------------- Grandeurs analytiques de reference --------------------
    modele_agrege = mm1_metrics(LAMBDA_EFFECTIF, MU_TOTAL)            # systeme vu comme 1 file M/M/1 globale
    modele_tandem = tandem_jackson_metrics(LAMBDA_EFFECTIF, MU_ETAGES, NB_SERVEURS_ETAGES)  # detail par etage

    if CAPACITE_FILE_ENTREE is not None:
        modele_fini = mm1k_metrics(LAMBDA_EFFECTIF, MU_TOTAL, CAPACITE_FILE_ENTREE)
    else:
        modele_fini = None

    # -------------------- Grandeurs empiriques (simulation) --------------------
    wq_entree_sim = moyenne(stats.temps_attente_entree)
    wq_etages_sim = [moyenne(w) for w in stats.temps_attente_etage]
    ts_etages_sim = [moyenne(s) for s in stats.temps_service_etage]
    wq_total_sim = wq_entree_sim + sum(wq_etages_sim)
    w_total_sim = moyenne(stats.temps_sejour_total)
    taux_perte_sim = stats.nb_packets_perdus / max(stats.nb_packets_arrives, 1)
    taux_bouclage_moyen = moyenne(stats.nb_rebouclages)

    # -------------------- Affichage du resume --------------------
    print(f"\n--- PARAMETRES D'ENTREE ---")
    print(f"lambda (arrivee)              : {LAMBDA_ARRIVEE:.4f} packets/u.t.")
    print(f"lambda effectif (avec feedback): {LAMBDA_EFFECTIF:.4f} packets/u.t.  (p_rebouclage={PROBA_REBOUCLAGE})")
    print(f"mu_total (traitement pur)     : {MU_TOTAL:.4f} packets/u.t.  (1/temps_traitement_total={sum(TEMPS_SERVICE_ETAGES):.4f})")
    print(f"nb etages pipeline            : {NB_ETAGES_PIPELINE}")
    print(f"temps service par etage       : {['%.4f' % t for t in TEMPS_SERVICE_ETAGES]}")
    print(f"latence fixe par etage        : {['%.4f' % t for t in LATENCE_FIXE_ETAGES]}")
    print(f"serveurs par etage            : {NB_SERVEURS_ETAGES}")
    print(f"latence fixe totale (entree+etages) : {LATENCE_FIXE_TOTALE:.4f}")

    print(f"\n--- RESULTATS THEORIQUES (analytique) ---")
    if modele_agrege:
        print(f"[Modele mono-serveur equivalent, INDICATIF SEULEMENT -- ne represente PAS le "
              f"pipeline reel] rho={modele_agrege['rho']:.3f}  L={modele_agrege['L']:.3f}  "
              f"Lq={modele_agrege['Lq']:.3f}  W={modele_agrege['W']:.4f}  Wq={modele_agrege['Wq']:.4f}")
    else:
        print("[Modele mono-serveur equivalent]   SYSTEME INSTABLE (rho >= 1) !")
    print("[Reseau tandem/Jackson] = MODELE DE REFERENCE pour ce pipeline (utilise dans les graphiques) :")
    if modele_tandem:
        print(f"[Reseau tandem/Jackson] W={modele_tandem['W']:.4f}  Wq={modele_tandem['Wq']:.4f}  "
              f"L={modele_tandem['L']:.3f}  Lq={modele_tandem['Lq']:.3f}")
        for i, s in enumerate(modele_tandem["stages"]):
            print(f"    etage {i+1}: rho={s['rho']:.3f}  Wq={s['Wq']:.4f}  Lq={s['Lq']:.3f}")
    else:
        print("[Reseau tandem/Jackson] AU MOINS UN ETAGE INSTABLE (rho >= 1) !")
    if modele_fini:
        print(f"[Buffer fini M/M/1/K, approx. via modele mono-serveur equivalent]  "
              f"P_perte={modele_fini['P_loss']:.4%}  lambda_eff={modele_fini['lambda_eff']:.4f}  "
              f"Wq={modele_fini['Wq']:.4f}   (valeur indicative : la perte reelle depend de la "
              f"congestion du 1er etage, voir taux de perte simule ci-dessous)")

    print(f"\n--- RESULTATS EMPIRIQUES (simulation SimPy, apres warmup={DUREE_WARMUP}) ---")
    print(f"packets arrives / sortis / perdus : {stats.nb_packets_arrives} / {stats.nb_packets_sortis} / {stats.nb_packets_perdus}")
    print(f"taux de perte simule               : {taux_perte_sim:.4%}")
    print(f"nb moyen de rebouclages / packet    : {taux_bouclage_moyen:.4f}")
    print(f"temps attente file d'entree (Wq_e)  : {wq_entree_sim:.4f}")
    for i, w in enumerate(wq_etages_sim):
        print(f"temps attente etage {i+1} (Wq_{i+1})       : {w:.4f}   (service moyen mesure={ts_etages_sim[i]:.4f})")
    print(f"temps d'attente total (Wq)          : {wq_total_sim:.4f}")
    print(f"temps de sejour total moyen (W)     : {w_total_sim:.4f}")
    print(f"nb moyen de packets dans le systeme (L, loi de Little) : {analyse['L_empirique']:.3f}")

    # #####################################################################################
    # ==================================  GRAPHIQUES  =====================================
    # #####################################################################################

    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    fig.suptitle("Analyse de file d'attente -- pipeline de traitement de packets", fontsize=15, fontweight="bold")

    # ---- (1) Distribution du nombre de packets dans le systeme : theorie vs simulation ----
    # NB : le pipeline est un reseau de files EN TANDEM (pas une seule file M/M/1 equivalente).
    # La theorie de reference correcte est donc la convolution des lois geometriques de
    # chaque etage (reseau de Jackson, theoreme de Burke), pas un M/M/1 "agrege" mono-serveur.
    ax = axes[0, 0]
    n_range = np.arange(0, N_MAX_DISTRIB + 1)
    if modele_tandem:
        rhos_etages = [s["rho"] for s in modele_tandem["stages"]]
        p_theo = tandem_distribution(rhos_etages, N_MAX_DISTRIB)
        ax.plot(n_range, p_theo, "o-", color="crimson", label="P(n) theorique (reseau tandem/Jackson)")
    p_sim = np.array([analyse["distrib_prob"].get(n, 0.0) for n in n_range])
    ax.bar(n_range, p_sim, alpha=0.55, color="steelblue", label="P(n) simulee")
    ax.set_xlabel("Nombre de packets n dans le systeme")
    ax.set_ylabel("Probabilite P(n)")
    ax.set_title("Distribution du nombre de packets dans le systeme")
    ax.legend()
    ax.grid(alpha=0.3)

    # ---- (2) Trace temporelle n(t) sur une fenetre ----
    ax = axes[0, 1]
    t0 = DUREE_WARMUP
    t1 = min(DUREE_WARMUP + FENETRE_TRACE_TEMPORELLE, DUREE_SIMULATION)
    masque = (analyse["temps"] >= t0) & (analyse["temps"] <= t1)
    ax.step(analyse["temps"][masque], analyse["n_valeurs"][masque], where="post", color="darkorange")
    ax.set_xlabel("Temps")
    ax.set_ylabel("n(t) : nb packets dans le systeme")
    ax.set_title(f"Evolution temporelle de n(t)  [fenetre {t0:.0f}-{t1:.0f}]")
    ax.grid(alpha=0.3)

    # ---- (3)/(4) Courbes classiques Wq(rho) et Lq(rho) ----
    # On balaie lambda proportionnellement, et on affiche en abscisse le taux d'utilisation de
    # l'etage GOULOT D'ETRANGLEMENT (le plus charge), car c'est lui qui fixe la saturation du
    # systeme. Pour chaque lambda, Wq_total/Lq_total = somme sur tous les etages (reseau tandem).
    mu_c_etages = [MU_ETAGES[i] * NB_SERVEURS_ETAGES[i] for i in range(NB_ETAGES_PIPELINE)]
    mu_c_goulot = min(mu_c_etages)
    rhos_goulot = np.linspace(RHO_MIN, RHO_MAX, RHO_STEPS)
    wq_curve, lq_curve = [], []
    for r in rhos_goulot:
        lam_sweep = r * mu_c_goulot
        m = tandem_jackson_metrics(lam_sweep, MU_ETAGES, NB_SERVEURS_ETAGES)
        wq_curve.append(m["Wq"] if m else np.nan)
        lq_curve.append(m["Lq"] if m else np.nan)
    rho_actuel = LAMBDA_EFFECTIF / mu_c_goulot

    ax = axes[0, 2]
    ax.plot(rhos_goulot, wq_curve, color="seagreen", lw=2, label="Wq(rho) theorique (reseau tandem)")
    if rho_actuel < 1:
        ax.axvline(rho_actuel, color="grey", ls="--", lw=1, label=f"rho goulot actuel = {rho_actuel:.2f}")
        ax.scatter([rho_actuel], [wq_total_sim], color="red", zorder=5, label="Wq simule (point de fonctionnement)")
    ax.set_xlabel("Taux d'utilisation de l'etage goulot d'etranglement")
    ax.set_ylabel("Temps d'attente total moyen Wq")
    ax.set_title("Courbe classique Wq(rho)  (explosion pres de rho=1)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(rhos_goulot, lq_curve, color="mediumpurple", lw=2, label="Lq(rho) theorique (reseau tandem)")
    if rho_actuel < 1:
        ax.axvline(rho_actuel, color="grey", ls="--", lw=1)
        lq_sim_estime = LAMBDA_EFFECTIF * wq_total_sim  # loi de Little appliquee a la file d'attente
        ax.scatter([rho_actuel], [lq_sim_estime], color="red", zorder=5, label="Lq simule (via loi de Little)")
    ax.set_xlabel("Taux d'utilisation de l'etage goulot d'etranglement")
    ax.set_ylabel("Nb total moyen de packets en attente Lq")
    ax.set_title("Courbe classique Lq(rho)")
    ax.legend()
    ax.grid(alpha=0.3)

    # ---- (5) Utilisation (rho) par etage : theorique vs empirique ----
    ax = axes[1, 1]
    x = np.arange(NB_ETAGES_PIPELINE)
    rho_theo_etages = [LAMBDA_EFFECTIF / (MU_ETAGES[i] * NB_SERVEURS_ETAGES[i]) for i in range(NB_ETAGES_PIPELINE)]
    duree_utile = DUREE_SIMULATION - DUREE_WARMUP
    rho_sim_etages = [
        sum(stats.temps_service_etage[i]) / (duree_utile * NB_SERVEURS_ETAGES[i]) for i in range(NB_ETAGES_PIPELINE)
    ]
    largeur = 0.35
    ax.bar(x - largeur / 2, rho_theo_etages, largeur, label="rho theorique", color="slategray")
    ax.bar(x + largeur / 2, rho_sim_etages, largeur, label="rho simule", color="goldenrod")
    ax.axhline(1.0, color="red", ls=":", lw=1, label="saturation (rho=1)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"etage {i+1}" for i in range(NB_ETAGES_PIPELINE)])
    ax.set_ylabel("Taux d'utilisation rho")
    ax.set_title("Utilisation de chaque etage du pipeline")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # ---- (6) Distribution des temps de sejour total (empirique vs exponentielle theorique) ----
    ax = axes[1, 2]
    if len(stats.temps_sejour_total) > 0:
        ax.hist(stats.temps_sejour_total, bins=40, density=True, alpha=0.6, color="cornflowerblue",
                label="temps de sejour simule")
        if modele_tandem:
            # Somme de N temps de sejour (approx. exponentiels independants) -> reference Gamma/Erlang
            w_theo = modele_tandem["W"] + LATENCE_FIXE_TOTALE
            xs = np.linspace(0, max(stats.temps_sejour_total), 200)
            k = NB_ETAGES_PIPELINE
            theta = modele_tandem["W"] / k
            ax.plot(xs, gamma_pdf(xs - LATENCE_FIXE_TOTALE, k, theta), color="crimson", lw=2,
                    label=f"reference Gamma/Erlang (W_theo={w_theo:.3f}, k={k})")
    ax.set_xlabel("Temps de sejour total d'un packet")
    ax.set_ylabel("Densite de probabilite")
    ax.set_title("Distribution du temps de sejour total")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("resultats_file_attente_pipeline.png", dpi=130)
    print("\nFigure sauvegardee : resultats_file_attente_pipeline.png")
    plt.show()


if __name__ == "__main__":
    main()
