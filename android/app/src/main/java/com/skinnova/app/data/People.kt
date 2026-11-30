package com.skinnova.app.data

import com.skinnova.app.model.SnJson
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

@Serializable
data class Person(val id: String, val profile: Profile)

/** Family profiles. Pure: JVM-tested. The owner is always [ME] and cannot be removed. A result keeps the id of the person it was made for, so advice that depends on age, pregnancy or allergies never uses someone else's profile. */
data class People(val me: Profile = Profile(), val others: List<Person> = emptyList(), val active: String = ME) {
    val all: List<Person> get() = listOf(Person(ME, me)) + others
    val current: Profile get() = find(active) ?: me
    /** Results made before family profiles carry no id: they belong to the owner. null = this person was removed. */
    fun find(id: String): Profile? = if (id.isEmpty() || id == ME) me else others.firstOrNull { it.id == id }?.profile
    /** For safety notes about a saved result. A removed person is treated with every caution switched on, never as the current person. */
    fun forResult(id: String): Profile = find(id) ?: Profile(pregnant = true, conditions = Profile.CONDITIONS)
    fun select(id: String) = if (find(id) != null) copy(active = id.ifEmpty { ME }) else this
    fun save(p: Profile) = if (active == ME || find(active) == null) copy(me = p) else copy(others = others.map { if (it.id == active) Person(it.id, p) else it })
    fun add(id: String, p: Profile) = if (others.size >= MAX_OTHERS || id.isEmpty() || find(id) != null) this else copy(others = others + Person(id, p), active = id)
    fun remove(id: String) = if (id == ME) this else copy(others = others.filter { it.id != id }, active = if (active == id) ME else active)

    /** Same file as before: the owner's fields stay at the top level, so an older app version still reads the owner's profile. */
    fun toJson(): String = JsonObject(SnJson.encodeToJsonElement(Profile.serializer(), me).jsonObject + mapOf<String, JsonElement>("others" to SnJson.encodeToJsonElement(kotlinx.serialization.builtins.ListSerializer(Person.serializer()), others), "active" to JsonPrimitive(active))).toString()

    companion object {
        const val ME = "me"; const val MAX_OTHERS = 7
        fun fromJson(s: String): People {
            val o = SnJson.parseToJsonElement(s).jsonObject; val me = SnJson.decodeFromJsonElement(Profile.serializer(), o)
            val others = runCatching { SnJson.decodeFromJsonElement(kotlinx.serialization.builtins.ListSerializer(Person.serializer()), o["others"]!!) }.getOrDefault(emptyList()).filter { it.id.isNotEmpty() && it.id != ME }.distinctBy { it.id }.take(MAX_OTHERS)
            return People(me, others).select((o["active"] as? JsonPrimitive)?.content ?: ME)
        }
    }
}
