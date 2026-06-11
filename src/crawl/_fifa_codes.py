"""FIFA 3-letter country codes -> canonical (martj42) country names.

Used by crawlers that read Wikipedia ``{{flagicon|XXX}}`` markup (UCL finals,
etc.). Only codes we are likely to encounter for footballing nations are
included; unknown codes fall through to ``None`` and are recorded as such.
"""
from __future__ import annotations

FIFA_CODE_TO_COUNTRY: dict[str, str] = {
    "ARG": "Argentina", "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium",
    "BIH": "Bosnia-Herzegovina", "BRA": "Brazil", "CAN": "Canada", "CHI": "Chile",
    "CHN": "China", "CIV": "Ivory Coast", "CMR": "Cameroon", "COD": "DR Congo",
    "COL": "Colombia", "CPV": "Cape Verde", "CRC": "Costa Rica", "CRO": "Croatia",
    "CUW": "Curaçao", "CZE": "Czechia", "DEN": "Denmark", "ECU": "Ecuador",
    "EGY": "Egypt", "ENG": "England", "ESP": "Spain", "FIN": "Finland",
    "FRA": "France", "GAB": "Gabon", "GEO": "Georgia", "GER": "Germany",
    "GHA": "Ghana", "GRE": "Greece", "GUI": "Guinea", "HAI": "Haiti",
    "HUN": "Hungary", "IRL": "Republic of Ireland", "IRN": "Iran", "IRQ": "Iraq",
    "ISL": "Iceland", "ISR": "Israel", "ITA": "Italy", "JAM": "Jamaica",
    "JPN": "Japan", "JOR": "Jordan", "KOR": "South Korea", "KVX": "Kosovo",
    "MAR": "Morocco", "MEX": "Mexico", "MKD": "North Macedonia", "MLI": "Mali",
    "MNE": "Montenegro", "NED": "Netherlands", "NGA": "Nigeria", "NOR": "Norway",
    "NZL": "New Zealand", "PAN": "Panama", "PAR": "Paraguay", "PER": "Peru",
    "POL": "Poland", "POR": "Portugal", "PRK": "North Korea", "QAT": "Qatar",
    "ROU": "Romania", "RSA": "South Africa", "RUS": "Russia", "SCO": "Scotland",
    "SEN": "Senegal", "SRB": "Serbia", "SUI": "Switzerland", "SVK": "Slovakia",
    "SVN": "Slovenia", "SWE": "Sweden", "TUN": "Tunisia", "TUR": "Turkey",
    "UKR": "Ukraine", "URU": "Uruguay", "USA": "United States", "UZB": "Uzbekistan",
    "VEN": "Venezuela", "WAL": "Wales", "ALG": "Algeria", "ANG": "Angola",
    "ARM": "Armenia", "AZE": "Azerbaijan", "BFA": "Burkina Faso", "BUL": "Bulgaria",
    "DZA": "Algeria", "GAM": "Gambia", "GNB": "Guinea-Bissau", "HON": "Honduras",
    "KSA": "Saudi Arabia", "NIR": "Northern Ireland", "SLE": "Sierra Leone",
    "TOG": "Togo", "ALB": "Albania", "BEN": "Benin", "COG": "Congo",
    "EQG": "Equatorial Guinea", "GUM": "Guam", "LBR": "Liberia", "LUX": "Luxembourg",
    "MAD": "Madagascar", "MTN": "Mauritania", "NAM": "Namibia", "PHI": "Philippines",
    "ZAM": "Zambia", "ZIM": "Zimbabwe",
}


def fifa_code_to_country(code: str) -> str | None:
    if not code:
        return None
    return FIFA_CODE_TO_COUNTRY.get(code.strip().upper())
