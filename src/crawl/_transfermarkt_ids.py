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
    "Senegal": 3499, "Japan": 3435, "South Korea": 3457, "Switzerland": 3384,
    "Denmark": 3436, "Austria": 3383, "Ecuador": 4344, "Norway": 3447,
    "Serbia": 3438, "Poland": 3442, "Australia": 3433, "Canada": 5294,
    "Egypt": 3672, "Ivory Coast": 3591, "Nigeria": 3444, "Ghana": 3441,
    "Algeria": 3614, "Tunisia": 3670, "Cameroon": 3434, "Paraguay": 3589,
    "Peru": 3525, "Chile": 3592, "Scotland": 3380, "Turkey": 3381,
    "Ukraine": 3387, "Sweden": 3557, "Iran": 3582, "Saudi Arabia": 3807,
    "Qatar": 11035, "Iraq": 3845, "Uzbekistan": 3811, "Jordan": 11201,
    "South Africa": 3806, "Cape Verde": 18741, "Curaçao": 18742,
    "DR Congo": 3744, "Panama": 8769, "Haiti": 8772, "New Zealand": 5972,
    "Bosnia-Herzegovina": 3445, "Czechia": 3267,
}
