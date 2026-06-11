"""Canonical team name -> Transfermarkt national-team ``verein`` id.

These ids are stable Transfermarkt identifiers for the senior men's national
teams. Used by ``fetch_transfermarkt`` to build the squad-value URL
``/<slug>/startseite/verein/<id>`` (the slug is cosmetic; the id is what
resolves). Any team missing here, or whose page can't be parsed, is imputed.
"""
from __future__ import annotations

# verein ids verified against transfermarkt.com national-team pages.
TM_TEAM_IDS: dict[str, int] = {
    "Argentina": 3437, "France": 3377, "Brazil": 3439, "England": 3299,
    "Spain": 3375, "Germany": 3262, "Portugal": 3300, "Netherlands": 3379,
    "Belgium": 3382, "Croatia": 3556, "Italy": 3376, "Uruguay": 3449,
    "Colombia": 3816, "Mexico": 6303, "United States": 3505, "Morocco": 3575,
    "Senegal": 3499, "Japan": 3435, "South Korea": 3589, "Switzerland": 3384,
    "Denmark": 3436, "Austria": 3383, "Ecuador": 5750, "Norway": 3440,
    "Serbia": 3438, "Poland": 3442, "Australia": 3433, "Canada": 3510,
    "Egypt": 3672, "Ivory Coast": 3591, "Nigeria": 3444, "Ghana": 3441,
    "Algeria": 3614, "Tunisia": 3670, "Cameroon": 3434, "Paraguay": 3581,
    "Peru": 3584, "Chile": 3592, "Scotland": 3380, "Turkey": 3381,
    "Ukraine": 3387, "Sweden": 3557, "Iran": 3582, "Saudi Arabia": 3807,
    "Qatar": 14162, "Iraq": 3560, "Uzbekistan": 3563, "Jordan": 15737,
    "South Africa": 3806, "Cape Verde": 4311, "Curaçao": 32364,
    "DR Congo": 3854, "Panama": 3577, "Haiti": 14161, "New Zealand": 9171,
    "Bosnia-Herzegovina": 3446, "Czechia": 3445,
    # round 2: historical-coverage additions (verified via TM quick search);
    # Panama corrected 8769 -> 3577 (8769 resolved to Växjö BK); title-guard
    # also exposed wrong ids for South Korea/Peru/Canada/Qatar/Ecuador (fixed).
    "Russia": 3448, "Iceland": 3574, "Costa Rica": 8497, "Wales": 3864,
}
