/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-9-24
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <rttr/rttr_enable.h>

#include "gobot/core/types.hpp"
#include "gobot/core/macros.hpp"
#include "gobot/core/notification_enum.hpp"
#include "gobot/core/spin_lock.hpp"
#include "gobot/core/object_id.hpp"


// Do nothing for 1
#define GOBOT_CLASS_1(...)    \


#define GOBOT_CLASS_2(Class, BaseClass)                                                             \
protected:                                                                                          \
    static FORCE_INLINE auto GetNotificationCallBack() -> void(Object::*)(NotificationType) {                    \
         return (void(Object::*)(NotificationType)) &Class::NotificationCallBack;                                \
    }                                                                                               \
    void NotificationImpl(NotificationType notification, bool reversed) override {                  \
        if (!reversed) { BaseClass::NotificationImpl(notification, reversed); }                     \
                                                                                                    \
	    if (Class::GetNotificationCallBack() != BaseClass::GetNotificationCallBack()) {             \
            NotificationCallBack(notification);                                                             \
		}                                                                                           \
		if (reversed) { BaseClass::NotificationImpl(notification, reversed); }                      \
    }

// Unsupported usage.
#define GOBOT_CLASS_3(...) static_assert(false, "GOBCLASS can only have 1 or 2 parameter, but you give 3!");
#define GOBOT_CLASS_4(...) static_assert(false, "GOBCLASS can only have 1 or 2 parameter, but you give 4!");
#define GOBOT_CLASS_5(...) static_assert(false, "GOBCLASS can only have 1 or 2 parameter, but you give 5!");
#define GOBOT_CLASS_6(...) static_assert(false, "GOBCLASS can only have 1 or 2 parameter, but you give 6!");


#define GOBOT_CLASS_PARAM(x) CAT2(GOBOT_CLASS_, x)

#define GOBOT_CLASS_TO_RTTR(A, ...) RTTR_ENABLE(__VA_ARGS__)


#define GOBCLASS(...)                                             \
    GOBOT_CLASS_PARAM(PP_NARG_COUNT(__VA_ARGS__))(__VA_ARGS__)    \
    GOBOT_CLASS_TO_RTTR(__VA_ARGS__)


namespace gobot {


enum class PropertyHint {
    None,       ///< no hint provided.
    Range,      ///< hint_text = "min,max[,step][,or_greater][,or_less][,hide_slider][,radians][,degrees][,exp][,suffix:<keyword>] range.
    Flags,      ///< hint_text= "flag1,flag2,etc" (as bit flags)
    File,       ///< a file path must be passed, hint_text (optionally) is a filter "*.png,*.wav,*.doc,"
    Dir,        ///< a directory path must be passed
    GlobalFile, ///< a file path must be passed, hint_text (optionally) is a filter "*.png,*.wav,*.doc,"
    GlobalDir,  ///< a directory path must be passed

    MultilineText,
};

enum class PropertyUsageFlags {
    None = 0,
    Storage = 1 << 1,
    Editor = 1 << 2,
    NotSharedOnClone = 1 << 3,
    Default = Storage | Editor
};



struct PropertyRange {
    std::optional<double> min;
    std::optional<double> max;
    double step = 0.0;
    bool clamp_input = false;
    bool use_slider = false;

    bool operator==(const PropertyRange&) const = default;
};

struct PropertyCondition {
    enum class Op {
        Equals,
        NotEquals,
        In,
        NotIn,
        IsValidRef,
        IsNullRef,
    };

    std::string property;
    Op op = Op::Equals;
    std::vector<Variant> values;

    static PropertyCondition Equals(std::string prop, Variant value) {
        return PropertyCondition{std::move(prop), Op::Equals, {std::move(value)}};
    }

    static PropertyCondition NotEquals(std::string prop, Variant value) {
        return PropertyCondition{std::move(prop), Op::NotEquals, {std::move(value)}};
    }

    static PropertyCondition In(std::string prop, std::vector<Variant> allowed) {
        return PropertyCondition{std::move(prop), Op::In, std::move(allowed)};
    }

    static PropertyCondition NotIn(std::string prop, std::vector<Variant> disallowed) {
        return PropertyCondition{std::move(prop), Op::NotIn, std::move(disallowed)};
    }

    static PropertyCondition IsValidRef(std::string prop) {
        return PropertyCondition{std::move(prop), Op::IsValidRef, {}};
    }

    static PropertyCondition IsNullRef(std::string prop) {
        return PropertyCondition{std::move(prop), Op::IsNullRef, {}};
    }

    bool operator==(const PropertyCondition&) const = default;
};

struct PropertyUnitRule {
    std::vector<PropertyCondition> when;
    std::string unit;
    bool radians_as_degrees = false;

    bool operator==(const PropertyUnitRule&) const = default;
};

struct PropertyContainerInfo {
    bool resizable = true;
    std::optional<std::size_t> fixed_size;
    std::optional<std::size_t> min_size;
    std::optional<std::size_t> max_size;
    std::vector<std::string> element_labels;

    bool operator==(const PropertyContainerInfo&) const = default;
};

struct PropertyInfo {
    static constexpr int kDefaultRestorePriority = 20;

    std::string name;
    PropertyHint hint = PropertyHint::None;
    std::string hint_string;
    PropertyUsageFlags usage = PropertyUsageFlags::Default;
    std::string tool_tip;
    int restore_priority = kDefaultRestorePriority;
    bool deferred_restore = false;
    bool instance_overridable = true;
    std::vector<std::string> depends_on;
    std::string group;
    bool group_default_open = true;
    std::optional<PropertyRange> range;
    std::string unit;
    bool radians_as_degrees = false;
    std::vector<PropertyUnitRule> unit_rules;
    std::vector<PropertyCondition> visible_when;
    PropertyContainerInfo container_info;

    PropertyInfo& SetName(const std::string& _name) {
        name = _name;
        return *this;
    }

    PropertyInfo& SetHint(const PropertyHint& property_hint) {
        hint = property_hint;
        return *this;
    }

    PropertyInfo& SetHintString(const std::string& _hint_string) {
        hint_string = _hint_string;
        return *this;
    }

    PropertyInfo& SetUsageFlags(const PropertyUsageFlags& property_usage_flags) {
        usage = property_usage_flags;
        return *this;
    }

    PropertyInfo& SetToolTip(const std::string& _tool_tip) {
        tool_tip = _tool_tip;
        return *this;
    }

    PropertyInfo& SetRestorePriority(int priority) {
        restore_priority = priority;
        return *this;
    }

    PropertyInfo& SetDeferredRestore(bool deferred = true) {
        deferred_restore = deferred;
        return *this;
    }

    PropertyInfo& SetInstanceOverridable(bool overridable) {
        instance_overridable = overridable;
        return *this;
    }

    PropertyInfo& SetDependsOn(std::vector<std::string> dependencies) {
        depends_on = std::move(dependencies);
        return *this;
    }

    PropertyInfo& SetGroup(std::string group_name, bool default_open = true) {
        group = std::move(group_name);
        group_default_open = default_open;
        return *this;
    }

    PropertyInfo& SetRange(PropertyRange property_range) {
        range = std::move(property_range);
        return *this;
    }

    PropertyInfo& SetRange(std::optional<double> min_value,
                           std::optional<double> max_value,
                           double step = 0.0,
                           bool use_slider = false,
                           bool clamp_input = false) {
        PropertyRange property_range;
        property_range.min = min_value;
        property_range.max = max_value;
        property_range.step = step;
        property_range.use_slider = use_slider;
        property_range.clamp_input = clamp_input;
        range = std::move(property_range);
        return *this;
    }

    PropertyInfo& SetUnit(std::string unit_str, bool display_radians_as_degrees = false) {
        unit = std::move(unit_str);
        radians_as_degrees = display_radians_as_degrees;
        return *this;
    }

    PropertyInfo& AddUnitRule(PropertyUnitRule rule) {
        unit_rules.push_back(std::move(rule));
        return *this;
    }

    PropertyInfo& SetVisibleWhen(std::vector<PropertyCondition> conditions) {
        visible_when = std::move(conditions);
        return *this;
    }

    PropertyInfo& AddVisibleWhen(PropertyCondition condition) {
        visible_when.push_back(std::move(condition));
        return *this;
    }

    PropertyInfo& SetContainerInfo(PropertyContainerInfo info) {
        container_info = std::move(info);
        return *this;
    }

    PropertyInfo& SetFixedContainerSize(std::size_t size,
                                        std::vector<std::string> element_labels = {}) {
        container_info.resizable = false;
        container_info.fixed_size = size;
        container_info.min_size = size;
        container_info.max_size = size;
        container_info.element_labels = std::move(element_labels);
        return *this;
    }


    bool operator==(const PropertyInfo &property_info) const = default;

    bool operator<(const PropertyInfo &p_info) const {
        return name < p_info.name;
    }

};

GOBOT_EXPORT extern const char* const PROPERTY_INFO_KEY;

GOBOT_EXPORT MetaData AddMetaPropertyInfo(const PropertyInfo& property_info);


class GOBOT_EXPORT Object {
    GOBCLASS(Object)
public:
    Object();

    Object(const Object&) = delete;
    Object& operator=(const Object&) = delete;
    Object(Object&&) = delete;
    Object& operator=(Object&&) = delete;

    virtual ~Object();

    [[nodiscard]] FORCE_INLINE std::string_view GetClassStringName() const { return get_type().get_name().data(); }

    [[nodiscard]] FORCE_INLINE Type GetType() const { return get_type(); }

    template <typename T, typename... Args>
    static T* New(Args&&... args) {
        static_assert(std::is_base_of_v<Object, T>, "Object must be the base of T");
        auto* obj = new T(std::forward<Args>(args)...);
        obj->PostNew();
        return obj;
    }

    template <typename T>
    static void Delete(T* object) {
        static_assert(std::is_base_of_v<Object, T>, "Object must be the base of T");
        object->PreDelete();
        delete object;
    }

    template <class T>
    static T* PointerCastTo(Object *object) {
        return dynamic_cast<T*>(object);
    }

    template <class T>
    static const T* PointerCastTo(const Object *object) {
        return dynamic_cast<const T*>(object);
    }

    bool Set(const std::string& name, Variant value);

    static Type GetDerivedTypeByInstance(Instance instance) {
        auto raw_type = instance.get_type().get_raw_type();
        Instance obj = raw_type.is_wrapper() ? instance.get_wrapped_instance() : instance;
        return obj.get_derived_type();
    }

    static Instance GetWrapperInstance(Instance instance) {
        auto raw_type = instance.get_type().get_raw_type();
        return raw_type.is_wrapper() ? instance.get_wrapped_instance() : instance;
    }

    [[nodiscard]] Variant Get(const std::string& name) const;

    Type GetPropertyType(const std::string& name) const;

    [[nodiscard]] virtual bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const;

    [[nodiscard]] ALWAYS_INLINE bool IsRefCounted() const { return type_is_reference_; }

    [[nodiscard]] ALWAYS_INLINE ObjectID GetInstanceId() const { return instance_id_; }

protected:

    /// Notification
    void NotificationCallBack(NotificationType notification) {}

    static FORCE_INLINE auto GetNotificationCallBack() -> void(Object::*)(NotificationType)  {
        return &Object::NotificationCallBack;
    }

    virtual void NotificationImpl(NotificationType notification, bool reversed) {
    }

public:
    // Notification
    void Notification(NotificationType notification, bool reversed = false) {
        NotificationImpl(notification, reversed);
    }

private:
    void PostNew() {
        Notification(NotificationType::PostNew);
    }

    void PreDelete() {
        Notification(NotificationType::PreDelete, true);
    }


    FORCE_INLINE void ConstructObject(bool reference);

    explicit Object(bool reference);

private:
    friend class RefCounted;
    bool type_is_reference_ = false;
    ObjectID instance_id_;
};


class GOBOT_EXPORT ObjectDB {
// This needs to add up to 63, 1 bit is for reference.
#define OBJECTDB_VALIDATOR_BITS 39
#define OBJECTDB_VALIDATOR_MASK ((uint64_t(1) << OBJECTDB_VALIDATOR_BITS) - 1)
#define OBJECTDB_SLOT_MAX_COUNT_BITS 24
#define OBJECTDB_SLOT_MAX_COUNT_MASK ((uint64_t(1) << OBJECTDB_SLOT_MAX_COUNT_BITS) - 1)
#define OBJECTDB_REFERENCE_BIT (uint64_t(1) << (OBJECTDB_SLOT_MAX_COUNT_BITS + OBJECTDB_VALIDATOR_BITS))

public:

    struct ObjectSlot { // 128 bits per slot.
        uint64_t validator : OBJECTDB_VALIDATOR_BITS;
        uint64_t next_free : OBJECTDB_SLOT_MAX_COUNT_BITS;
        uint64_t is_ref_counted : 1;
        Object *object = nullptr;
    };

    static Object* GetInstance(ObjectID id);

private:
    static ObjectID AddInstance(Object *object);

    static void RemoveInstance(Object *object);

private:
    friend class Object;

    static SpinLock s_spin_lock;
    static uint32_t s_slot_count;
    static uint32_t s_slot_max;
    static ObjectSlot* s_object_slots;
    static uint64_t s_validator_counter;

};

} // end of namespace gobot
