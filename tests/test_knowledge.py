def test_faq_is_parsed_into_titled_entries(kb):
    assert len(kb.entries) >= 15
    assert all(e.title.endswith("?") for e in kb.entries)


def test_retrieval_ranks_the_relevant_entry_first(kb):
    assert kb.search("plafond Livret A")[0]["source"] == "Quel est le plafond du Livret A ?"
    assert kb.search("obtenir un RIB")[0]["source"] == "Comment obtenir un RIB ?"


def test_retrieval_returns_nothing_for_unrelated_query(kb):
    assert kb.search("recette tarte tatin") == []
