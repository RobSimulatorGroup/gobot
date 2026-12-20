/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/object.hpp"

#include <mutex>
#include <utility>

#include "gobot/core/notification_enum.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {

const char* const PROPERTY_INFO_KEY = "PROPERTY_INFO_KEY";

MetaData AddMetaPropertyInfo(const PropertyInfo& property_info) {
    return rttr::metadata(PROPERTY_INFO_KEY, property_info);
}

Object::Object() {
    ConstructObject(false);
}

void Object::ConstructObject(bool reference) {
    type_is_reference_ = reference;
    instance_id_ = ObjectDB::AddInstance(this);
}

Object::Object(bool reference) {
    ConstructObject(reference);
}

Object::~Object() {
    if (instance_id_ != ObjectID()) {
        ObjectDB::RemoveInstance(this);
        instance_id_ = ObjectID();
    }
}

bool Object::Set(const std::string& name, Variant value) {
    auto type = GetType();
    auto property = type.get_property(name);
    if (!property.is_valid() || property.is_readonly() || !value.is_valid()) {
        return false;
    }

    const Type property_type = property.get_type();
    Variant candidate_value = std::move(value);
    if (property_type.is_valid() && candidate_value.get_type() != property_type) {
        Variant converted = candidate_value;
        if (converted.convert(property_type)) {
            candidate_value = std::move(converted);
        }
    }

    Variant accepted_value = candidate_value;
    if (!ValidatePropertyValue(name, candidate_value, &accepted_value)) {
        return false;
    }
    if (!accepted_value.is_valid()) {
        accepted_value = std::move(candidate_value);
    } else if (property_type.is_valid() && accepted_value.get_type() != property_type) {
        Variant converted = accepted_value;
        if (converted.convert(property_type)) {
            accepted_value = std::move(converted);
        }
    }

    Instance self(this);
    return property.set_value(self, accepted_value);
}


Variant Object::Get(const std::string& name) const {
    Variant res;

    auto type = GetType();
    res = type.get_property_value(name, Instance(this));

    return res;
}

Type Object::GetPropertyType(const std::string& name) const {
    auto property = GetType().get_property(name);
    return property.get_type();
}

bool Object::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    (void)property_name;
    if (!value.is_valid()) {
        return false;
    }
    if (out_accepted_value != nullptr) {
        *out_accepted_value = value;
    }
    return true;
}


SpinLock ObjectDB::s_spin_lock;
uint32_t ObjectDB::s_slot_count;
uint32_t ObjectDB::s_slot_max;
ObjectDB::ObjectSlot* ObjectDB::s_object_slots = nullptr;
uint64_t ObjectDB::s_validator_counter = 0;

Object* ObjectDB::GetInstance(ObjectID object_id) {
    const uint64_t id = object_id;
    if (id == 0) {
        return nullptr;
    }

    const uint32_t slot = id & OBJECTDB_SLOT_MAX_COUNT_MASK;
    const uint64_t validator = (id >> OBJECTDB_SLOT_MAX_COUNT_BITS) & OBJECTDB_VALIDATOR_MASK;
    const bool is_ref_counted = (id & OBJECTDB_REFERENCE_BIT) != 0;

    std::lock_guard<SpinLock> lock(s_spin_lock);

    Object* object = nullptr;
    if (slot < s_slot_max) {
        const ObjectSlot& object_slot = s_object_slots[slot];
        if (object_slot.object != nullptr &&
            object_slot.validator == validator &&
            object_slot.is_ref_counted == is_ref_counted) {
            object = object_slot.object;
        }
    }

    return object;
}

ObjectID ObjectDB::AddInstance(Object *object) {
    std::lock_guard<SpinLock> lock(s_spin_lock);

    // realloc to 2 * slots
    if (s_slot_count == s_slot_max) [[unlikely]] {
        if (s_slot_count == (1 << OBJECTDB_SLOT_MAX_COUNT_BITS)) {
            LOG_FATAL("slot_count to max slot count");
            GENERATE_TRAP();
        }

        uint32_t new_slot_max = s_slot_max > 0 ? s_slot_max * 2 : 1;

        s_object_slots = (ObjectSlot *)realloc(s_object_slots, sizeof(ObjectSlot) * new_slot_max);
        for (uint32_t i = s_slot_max; i < new_slot_max; i++) {
            s_object_slots[i].object = nullptr;
            s_object_slots[i].is_ref_counted = false;
            s_object_slots[i].next_free = i;
            s_object_slots[i].validator = 0;
        }
        s_slot_max = new_slot_max;
    }

    uint32_t slot = s_object_slots[s_slot_count].next_free;
    if (s_object_slots[slot].object != nullptr) [[unlikely]] {
        LOG_ERROR("The slot placed has a not null object");
        return {};
    }
    s_object_slots[slot].object = object;
    s_object_slots[slot].is_ref_counted = object->IsRefCounted();
    s_validator_counter = (s_validator_counter + 1) & OBJECTDB_VALIDATOR_MASK;
    if (s_validator_counter == 0) [[unlikely]] {
        s_validator_counter = 1;
    }
    s_object_slots[slot].validator = s_validator_counter;

    uint64_t id = s_validator_counter;
    id <<= OBJECTDB_SLOT_MAX_COUNT_BITS;
    id |= uint64_t(slot);

    if (object->IsRefCounted()) {
        id |= OBJECTDB_REFERENCE_BIT;
    }

    s_slot_count++;

    return ObjectID(id);
}

void ObjectDB::RemoveInstance(Object *object) {
    uint64_t t = object->GetInstanceId();
    uint32_t slot = t & OBJECTDB_SLOT_MAX_COUNT_MASK; //slot is always valid on valid object

    std::lock_guard<SpinLock> lock(s_spin_lock);

    //decrease slot count
    s_slot_count--;
    //set the free slot properly
    s_object_slots[s_slot_count].next_free = slot;
    //invalidate, so checks against it fail
    s_object_slots[slot].validator = 0;
    s_object_slots[slot].is_ref_counted = false;
    s_object_slots[slot].object = nullptr;
}


}

GOBOT_REGISTRATION {

    QuickEnumeration_<PropertyHint>("PropertyHint");

    QuickEnumeration_<PropertyUsageFlags>("PropertyUsageFlags");

    Class_<PropertyInfo>("PropertyInfo")
            .constructor()(CtorAsObject)
            .property("name", &gobot::PropertyInfo::name)
            .property("hint", &gobot::PropertyInfo::hint)
            .property("hint_string", &gobot::PropertyInfo::hint_string)
            .property("PropertyUsageFlags", &gobot::PropertyInfo::usage)
            .property("restore_priority", &gobot::PropertyInfo::restore_priority)
            .property("deferred_restore", &gobot::PropertyInfo::deferred_restore);

    Class_<Object>("Object")
            .constructor()(CtorAsRawPtr);


    QuickEnumeration_<NotificationType>("NotificationType");

};
