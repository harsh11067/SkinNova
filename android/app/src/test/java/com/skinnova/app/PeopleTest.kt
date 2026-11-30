package com.skinnova.app

import com.skinnova.app.data.*
import com.skinnova.app.model.SnJson
import org.junit.Assert.*
import org.junit.Test

class PeopleTest {
    private val mum = Profile(name = "Mum", ageBand = "40_59", pregnant = true, allergies = "lanolin", conditions = listOf("diabetes")); private val kid = Profile(name = "Kid", ageBand = "lt_12")
    private val p = People(me = mum).add("k1", kid)
    @Test fun aResultAlwaysUsesItsOwnPerson() { for (a in listOf("me", "k1")) { val x = p.select(a); assertEquals(mum, x.forResult("me")); assertEquals(mum, x.forResult("")); assertEquals(kid, x.forResult("k1")) } }
    @Test fun removedPersonGetsEveryCautionAndNeverTheCurrentProfile() { val x = p.remove("k1"); val r = x.forResult("k1"); assertTrue(r.pregnant); assertEquals(Profile.CONDITIONS.toSet(), r.conditions.toSet()); assertNotEquals(mum, r); assertEquals("me", x.active); assertEquals(mum, x.current) }
    @Test fun theOwnerCannotBeRemoved() { assertEquals(p, p.remove("me")) }
    @Test fun savingChangesOnlyTheSelectedPerson() { val x = p.save(kid.copy(allergies = "wool")); assertEquals(mum, x.me); assertEquals("wool", x.find("k1")!!.allergies); val y = p.select("me").save(mum.copy(name = "M")); assertEquals(kid, y.find("k1")); assertEquals("M", y.me.name) }
    @Test fun limitsAndBadIds() { var x = People(); repeat(20) { x = x.add("p$it", kid) }; assertEquals(People.MAX_OTHERS, x.others.size); assertEquals(p, p.add("k1", mum)); assertEquals(p, p.add("me", mum)); assertEquals(p, p.add("", mum)); assertEquals(p, p.select("nobody")) }
    @Test fun roundTrip() { assertEquals(p, People.fromJson(p.toJson())); assertEquals(People(), People.fromJson(People().toJson())) }
    @Test fun fileOfAnOlderAppOpens() { val old = SnJson.encodeToString(Profile.serializer(), mum); assertEquals(People(me = mum), People.fromJson(old)) }
    @Test fun anOlderAppStillReadsTheOwner() { assertEquals(mum, SnJson.decodeFromString(Profile.serializer(), p.toJson())) }
    @Test fun damagedListNeverLosesTheOwner() { for (bad in listOf("\"x\"", "[{\"id\":1}]", "null", "[{\"id\":\"me\",\"profile\":{\"name\":\"Evil\"}}]")) { val s = SnJson.encodeToString(Profile.serializer(), mum).dropLast(1) + ",\"others\":$bad,\"active\":\"zz\"}"; val x = People.fromJson(s); assertEquals(mum, x.me); assertTrue(x.others.isEmpty()); assertEquals("me", x.active) } }
}
