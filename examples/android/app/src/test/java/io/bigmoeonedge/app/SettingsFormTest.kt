package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.ConfigState
import io.bigmoeonedge.app.engine.ParamSpec
import io.bigmoeonedge.app.engine.PlanDecision
import io.bigmoeonedge.app.engine.ValueSource
import io.bigmoeonedge.app.engine.advancedCards
import io.bigmoeonedge.app.engine.differsFromPlan
import io.bigmoeonedge.app.engine.loadTargetChosen
import io.bigmoeonedge.app.engine.setByYou
import io.bigmoeonedge.app.engine.resettableKeys
import io.bigmoeonedge.app.engine.sameValue
import io.bigmoeonedge.app.engine.settingsCards
import io.bigmoeonedge.app.engine.searchSettings
import io.bigmoeonedge.app.engine.SettingsSearchIndex
import io.bigmoeonedge.app.engine.settingsMatch
import io.bigmoeonedge.app.engine.valueSource
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The settings form as one card per group, worked out from the parameter table alone. */
class SettingsFormTest {
    private val table = ParamSpec.parse(
        JSONArray(
            """[
              {"key":"model","label":"Model","type":"path","group":"model","group_label":"Model","group_order":0,
               "group_read_only":true,"level":"basic","help":"The gguf."},
              {"key":"io","label":"Read lanes","type":"int","group":"stream","group_label":"Streaming","group_order":2,
               "group_help":"How experts are read.","level":"advanced","form":true,"help":"Parallel reads.","flag":"--io","default":4},
              {"key":"cache","label":"Expert cache","type":"int","group":"cache","group_label":"Cache","group_order":1,
               "level":"basic","help":"How big the cache is.","default":"auto"},
              {"key":"warm","label":"Warm start","type":"bool","group":"cache","group_label":"Cache","group_order":1,
               "level":"basic","form":false,"help":"Reads the cache in ahead.","default":false},
              {"key":"dbg","label":"Trace","type":"bool","group":"cache","group_label":"Cache","group_order":1,
               "level":"debug","help":"Logs every read.","flag":"--trace","default":false},
              {"key":"exp","label":"Drop cold","type":"float","group":"cache","group_label":"Cache","group_order":1,
               "level":"experimental","help":"Skips experts.","default":0}
            ]""",
        ),
    )

    private fun legacySearch(params: List<ParamSpec>, query: String): List<ParamSpec> {
        if (query.trim().split(Regex("[\\s_-]+")).all { it.isEmpty() }) return emptyList()
        return params.filter { it.type != "path" || it.groupReadOnly }.distinctBy { it.key }.mapNotNull { spec ->
            val primary = listOf(spec.label, spec.key, spec.flag)
            val secondary = listOf(spec.group, spec.groupLabel, spec.level)
            val help = listOf(spec.help, spec.details) + spec.choices.flatMap { listOf(it.first, it.second) } +
                spec.special.map { it.second }
            val rank = when {
                settingsMatch(query, *primary.toTypedArray()) -> 0
                settingsMatch(query, *(primary + secondary).toTypedArray()) -> 1
                settingsMatch(query, *(primary + secondary + help).toTypedArray()) -> 2
                else -> return@mapNotNull null
            }
            spec to rank
        }.sortedBy { it.second }.map { it.first }
    }

    @Test
    fun indexedSearchMatchesLegacyOnLargeSchemaAndMeasuresQueryCost() {
        val large = (0 until 35).flatMap { n -> table.map { it.copy(key = "${it.key}-$n") } }
        val index = SettingsSearchIndex(large)
        val queries = listOf("c", "ca", "cac", "cache", "expert cache", "trace", "parallel reads", "missing")
        for (query in queries) assertEquals(legacySearch(large, query), index.search(query))
        fun measure(search: (String) -> List<ParamSpec>): Long {
            var count = 0
            val start = System.nanoTime()
            repeat(20) { queries.forEach { count += search(it).size } }
            val elapsed = System.nanoTime() - start
            assertTrue(count > 0)
            return elapsed
        }
        // Warm both implementations, then use alternating order.
        measure { legacySearch(large, it) }; measure(index::search)
        val old1 = measure { legacySearch(large, it) }
        val new1 = measure(index::search)
        val new2 = measure(index::search)
        val old2 = measure { legacySearch(large, it) }
        println("Search microbenchmark: ${large.size} synthetic rows, 320 queries each, legacy_ms=${(old1+old2)/1e6}, indexed_ms=${(new1+new2)/1e6}")
    }

    @Test
    fun reusedIndexKeepsStableRanksAcrossQueriesAndSchemaChanges() {
        val index = SettingsSearchIndex(table)
        for (q in listOf("c", "ca", "cache", "--trace", "drop cold", "parallel reads", "", "--", "absent")) {
            assertEquals(legacySearch(table, q), index.search(q))
        }
        assertEquals(listOf("cache", "warm", "dbg", "exp"), index.search("cache").map { it.key })
        val changed = table.map { if (it.key == "exp") it.copy(label = "New label") else it }
        assertTrue(SettingsSearchIndex(changed).search("drop cold").isEmpty())
        assertEquals(listOf("exp"), index.search("drop cold").map { it.key })
    }

    @Test
    fun searchFindsAdvancedAndBasicRowsWithoutDuplicates() {
        assertEquals(listOf("cache", "warm", "dbg", "exp"), searchSettings(table, "CaChE").map { it.key })
        assertEquals(listOf("dbg"), searchSettings(table, "--TRACE").map { it.key })
        assertEquals(listOf("exp"), searchSettings(table, "drop cold").map { it.key })
        // A help-text match is legitimate, but ranked after the exact label.
        assertEquals(listOf("cache", "exp"), searchSettings(table + table, "expert cache").map { it.key })
    }

    @Test
    fun searchMatchesGroupAndHelpButRanksDirectLabelsFirst() {
        assertEquals(listOf("io"), searchSettings(table, "parallel reads").map { it.key })
        assertEquals(listOf("cache", "warm"), searchSettings(table, "cache").take(2).map { it.key })
        assertEquals(listOf("warm"), searchSettings(table, "cache warm").map { it.key })
        assertTrue(settingsMatch("API-key", "Serve on the network", "API key"))
        assertTrue(searchSettings(table, "   ").isEmpty())
        assertFalse(settingsMatch("--", "Appearance"))
        assertTrue(searchSettings(table, "missing term").isEmpty())
    }

    @Test
    fun searchRetainsReadOnlyModelButExcludesNonEditableLaunchPaths() {
        val path = table.first().copy(key = "private-path", groupReadOnly = false)
        assertEquals(listOf("model"), searchSettings(table + path, "model").map { it.key })
        assertTrue(searchSettings(table + path, "private-path").isEmpty())
    }

    @Test
    fun cardsFollowTheGroupOrderAndListTheFormRowsInTableOrder() {
        val cards = settingsCards(table)
        assertEquals(listOf("model", "cache", "stream"), cards.map { it.group })
        assertTrue(cards[0].readOnly)
        // "form" decides, whatever the level; without it, a basic row is a form row.
        assertEquals(listOf("cache"), cards[1].params.map { it.key })
        assertEquals(listOf("io"), cards[2].params.map { it.key })
        assertEquals("How experts are read.", cards[2].help)
    }

    @Test
    fun aRowALinkPointsAtIsShownEvenOffTheForm() {
        val pinned = settingsCards(table, pinned = setOf("dbg", "warm"))
        assertEquals(listOf("cache", "warm", "dbg"), pinned[1].params.map { it.key })
    }

    @Test
    fun advancedSettingsHoldEveryOtherRowInTheSameGroups() {
        val adv = advancedCards(table)
        assertEquals(listOf("cache"), adv.map { it.group })
        assertEquals(listOf("warm", "dbg", "exp"), adv[0].params.map { it.key })
        // With the form's cards, every settable row appears exactly once.
        val all = (settingsCards(table) + adv).flatMap { c -> c.params.map { it.key } }.sorted()
        assertEquals(table.map { it.key }.sorted(), all)
        // A row the person set lives in "Set by you" instead.
        assertEquals(listOf("warm", "exp"), advancedCards(table, mine = setOf("dbg"))[0].params.map { it.key })
    }

    @Test
    fun resetAllLeavesTheLaunchFlagsAndTheReadOnlyGroup() {
        assertEquals(listOf("cache"), resettableKeys(listOf("model", "io", "cache"), setOf("io"), table))
    }

    @Test
    fun aValueComesFromThePersonThePlanOrTheDefault() {
        val decided = PlanDecision("cache", "4096", "derived", "r", "Expert cache", "set")
        val kept = decided.copy(group = "kept")
        assertEquals(ValueSource.YOU, valueSource(true, decided))
        assertEquals(ValueSource.PLAN, valueSource(false, decided))
        assertEquals(ValueSource.DEFAULT, valueSource(false, kept))
        assertEquals(ValueSource.DEFAULT, valueSource(false, null))
        // "Use plan value" only where the person's value is not the plan's.
        assertTrue(differsFromPlan(2048L, decided))
        assertFalse(differsFromPlan(4096L, decided))
        assertFalse(differsFromPlan(4096.0, decided))
        assertFalse(differsFromPlan(2048L, kept))
        assertTrue(sameValue(8, "8"))
        assertTrue(sameValue(8L, 8.0))
        assertFalse(sameValue("auto", 4096))
    }

    @Test
    fun setByYouListsEveryValueThePersonSetInTableOrderButTheModel() {
        val cfg = ConfigState.of(
            JSONObject(
                """{"values":{"model":"/m.gguf","io":4,"cache":"auto","dbg":true,"exp":0},"user_keys":["dbg","model","cache"],
                    "launch_keys":["model"],"reload_keys":["dbg"],"plan":[{"knob":"exp","value":"0","group":"set"}]}""",
            ),
        )
        assertEquals(setOf("model"), cfg.launchKeys)
        assertEquals(listOf("dbg"), cfg.reloadKeys)
        // On the form (cache) and off it (dbg) alike; the model is chosen on Models, not reset here.
        assertEquals(listOf("cache", "dbg"), setByYou(table, cfg).map { it.key })
        // Each row once: a value the person set leaves its group (the cache card, left empty, goes),
        // and a value set off the form is not pinned into its group either.
        val mine = setByYou(table, cfg).map { it.key }.toSet()
        assertEquals(listOf("model", "stream"), settingsCards(table, mine = mine).map { it.group })
        assertEquals(listOf("cache"), settingsCards(table)[1].params.map { it.key })
    }

    @Test
    fun whatALoadOpensIsTheReadOnlyGroupsValue() {
        val chosen = ConfigState.of(JSONObject("""{"values":{"model":"/m.gguf","io":4}}"""))
        val none = ConfigState.of(JSONObject("""{"values":{"model":"","io":4}}"""))
        assertTrue(loadTargetChosen(table, chosen))
        assertFalse(loadTargetChosen(table, none))
        assertFalse(loadTargetChosen(null, chosen))
        assertFalse(loadTargetChosen(table, null))
    }
}
