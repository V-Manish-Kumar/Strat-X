"""GraphQL operations limited to fields shown in GRID hackathon documentation."""

TITLES_QUERY = """
query Titles {
  titles {
    id
    name
  }
}
"""

TOURNAMENT_QUERY = """
query Tournament($tournamentId: ID!) {
  tournament(id: $tournamentId) {
    id
    name
  }
}
"""

CENTRAL_DATA_INTROSPECTION_QUERY = """
query VerifyCentralDataSchema {
  __schema {
    types {
      name
    }
  }
}
"""

SERIES_QUERY = """
query Series($seriesId: ID!) {
  series(id: $seriesId) {
    startTimeScheduled
    teams {
      baseInfo {
        id
        name
        logoUrl
      }
    }
    tournament {
      id
      name
    }
    title {
      nameShortened
      id
    }
  }
}
"""

SERIES_STATE_QUERY = """
query SeriesState($seriesId: ID!) {
  seriesState(id: $seriesId) {
    id
    started
    finished
    teams {
      id
      name
      won
    }
    games {
      teams {
        id
        players {
          id
          name
          kills
          deaths
        }
      }
    }
  }
}
"""

SERIES_STATE_INTROSPECTION_QUERY = """
query VerifySeriesStateSchema {
  __schema {
    types {
      name
    }
  }
}
"""
