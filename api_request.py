import requests
from predictions import predict_match

keys = ["***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***",
        "***CLE_SUPPRIMEE***"
        ]


NAME_FIXES = {
    "Felix Auger Aliassime": "Auger-Aliassime F.",
    "Alex de Minaur": "De Minaur A.",
    "Learner Tien": "Tien L.",
    "Carlos Alcaraz": "Alcaraz C.",
    "Alexander Zverev": "Zverev A.",
    "Lorenzo Musetti": "Musetti L.",
    "Novak Djokovic": "Djokovic N.",
    "Ben Shelton": "Shelton B.",
    "Jannik Sinner": "Sinner J.",
    "Pablo Carreño Busta": "Carreno Busta P.",
    "Botic Van de Zandschulp": "Van De Zandschulp B.",
    "Martin Damm Jr": "Damm M.",
    "Zeynep Sönmez": "Sonmez Z.",
}

def format_player(name):
    if name in NAME_FIXES:
        return NAME_FIXES[name]

    print("name not in NAME_FIXES", name)
    parts = name.split()
    first = parts[0]
    last = " ".join(parts[1:])
    return f"{last} {first[0]}."


tournamentCategories = {
    "grand-slam": "Grand Slam",
    "p250": "ATP250",
    "p500": "ATP500",
    "p1000": "Masters 1000"
}

surfaceCategories = {
    "Hardcourt": "Hard",
    "Red clay": "Clay",
    "Grass": "Grass"
}

roundCategories = {
    "Round of 128": "1st Round",
    "Round of 64": "2nd Round",
    "Round of 32": "3rd Round",
    "Round of 16": "4th Round",
    "Quarterfinals": "Quarterfinals",
    "Semifinals": "Semifinals",
    "Final": "The Final"
}

def hasRequestFailed(json):
    if "message" in json:
        print(json["message"])
        return True
    
    return False

def getPredictionsOnDay(day, month, year, bankroll, keyId = 0):
    matchPredictions = []

    if keyId >= len(keys):
        return [{"Error": "All API keys exhausted"}]


    key = keys[keyId]
    try:
        url = f"https://tennisapi1.p.rapidapi.com/api/tennis/category/3/events/{day}/{month}/{year}"
        headers = {
                    "x-rapidapi-host": "tennisapi1.p.rapidapi.com",
                    "x-rapidapi-key": key
                }

        r = requests.get(url, headers=headers)
        data = r.json()

        if hasRequestFailed(data) and keyId < len(keys) - 1:
            return getPredictionsOnDay(day, month, year, bankroll, keyId+1)

        urlW = f"https://tennisapi1.p.rapidapi.com/api/tennis/category/6/events/{day}/{month}/{year}"
        headersW = {
                    "x-rapidapi-host": "tennisapi1.p.rapidapi.com",
                    "x-rapidapi-key": key
                }

        rW = requests.get(urlW, headers=headersW)
        dataW = rW.json()

        if hasRequestFailed(dataW)  and keyId < len(keys) - 1:
            return getPredictionsOnDay(day, month, year, bankroll, keyId+1)

        # if data["message"]:
        #     print(data["message"])
        #     exit(1)

        print("keyId :", keyId)

        for match in data["events"] + dataW["events"]:
            type = match["eventFilters"]["category"][0]
            status = match["status"]["type"]

            if type != "singles" or status != "notstarted":
                continue

            idMatch = match["id"]
            playerA = format_player(match["homeTeam"]["name"])
            playerB = format_player(match["awayTeam"]["name"])
            roundName = match["roundInfo"]["name"]
            groundType = surfaceCategories[match["groundType"].split(" ")[0]]
            tournamentLevel = tournamentCategories[match["eventFilters"]["tournament"][0]]

            while True:
                urlOdds = f"https://tennisapi1.p.rapidapi.com/api/tennis/event/{idMatch}/odds/1/featured"
                headersOdds = {
                            "x-rapidapi-host": "tennisapi1.p.rapidapi.com",
                            "x-rapidapi-key": key
                        }
                
                rOdds = requests.get(urlOdds, headers=headersOdds)
                dataOdds = rOdds.json()

                if not hasRequestFailed(dataOdds):
                    break

                keyId += 1
                if keyId >= len(keys):
                    return matchPredictions

                key = keys[keyId]

            choices = dataOdds["featured"]["default"]["choices"]
            oddA = round(1.0 + eval(choices[0]["fractionalValue"]), 2)
            oddB = round(1.0 + eval(choices[1]["fractionalValue"]), 2)

            print(playerA, "vs", playerB, "[", tournamentLevel, ",", roundName, "on", groundType, "] Cotes :", oddA, "|", oddB)
            matchPredictions.append(predict_match(playerA, playerB, groundType, oddA, oddB, tournamentLevel, roundName, bankroll=bankroll))

        # print(matchPredictions)
    except Exception as e:
        matchPredictions.append({"Error": "Problem in main loop"})



    return matchPredictions
        


# getPredictionsOnDay(30, 1, 2026, 10)