import type { AccessGroup, OrgMember } from "../../types";
import { useT } from "../../i18n";
import type { ReactNode } from "react";

export type AudienceMode = "all" | "members" | "admins";

interface BotAccessSectionProps {
    mode: AudienceMode;
    onModeChange: (mode: AudienceMode) => void;
    members: OrgMember[];
    membersLoaded: boolean;
    membersLoading: boolean;
    membersError?: string;
    onRetryMembers: () => void;
    accessGroups: AccessGroup[];
    groupsLoading: boolean;
    groupsError?: string;
    onRetryGroups: () => void;
    selectedGroupIds: string[];
    onSelectedGroupIdsChange: (ids: string[]) => void;
    onManageGroups: () => void;
    canManageGroups: boolean;
    selectedIds: string[];
    onSelectedIdsChange: (ids: string[]) => void;
    searchQuery: string;
    onSearchQueryChange: (query: string) => void;
    error?: string;
}

function PeopleIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path strokeLinecap="round" strokeLinejoin="round" d="M16 19c0-2.2-1.8-4-4-4H7c-2.2 0-4 1.8-4 4" />
            <circle cx="9.5" cy="8" r="3" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 5.4a3 3 0 0 1 0 5.2M17.5 15.2c2 .5 3.5 2 3.5 3.8" />
        </svg>
    );
}

function SelectedPeopleIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="9" cy="8" r="3" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M3 19c0-2.8 2.7-5 6-5 1.2 0 2.3.3 3.2.8" />
            <path strokeLinecap="round" strokeLinejoin="round" d="m15 17 2 2 4-4" />
        </svg>
    );
}

function ShieldIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 3 5 6v5c0 4.6 2.8 8 7 10 4.2-2 7-5.4 7-10V6l-7-3Z" />
            <path strokeLinecap="round" strokeLinejoin="round" d="m9.5 12 1.7 1.7 3.6-3.7" />
        </svg>
    );
}

function GroupIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="8" cy="8" r="3" />
            <circle cx="17" cy="9" r="2.5" />
            <path strokeLinecap="round" d="M2.5 19c0-3 2.5-5 5.5-5s5.5 2 5.5 5M14 15c3.8-1.1 7.5 1 7.5 4" />
        </svg>
    );
}

function SearchIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="11" cy="11" r="6.5" />
            <path strokeLinecap="round" d="m16 16 4 4" />
        </svg>
    );
}

function memberName(member: OrgMember) {
    return [member.first_name, member.last_name].filter(Boolean).join(" ") || member.email;
}

export default function BotAccessSection({
    mode,
    onModeChange,
    members,
    membersLoaded,
    membersLoading,
    membersError,
    onRetryMembers,
    accessGroups,
    groupsLoading,
    groupsError,
    onRetryGroups,
    selectedGroupIds,
    onSelectedGroupIdsChange,
    onManageGroups,
    canManageGroups,
    selectedIds,
    onSelectedIdsChange,
    searchQuery,
    onSearchQueryChange,
    error,
}: BotAccessSectionProps) {
    const t = useT();
    const eligibleMembers = members.filter((member) => member.org_role !== "admin");
    const normalizedQuery = searchQuery.trim().toLocaleLowerCase();
    const filteredMembers = eligibleMembers.filter((member) => {
        if (!normalizedQuery) return true;
        return `${memberName(member)} ${member.email}`.toLocaleLowerCase().includes(normalizedQuery);
    });

    const toggleMember = (userId: string) => {
        onSelectedIdsChange(
            selectedIds.includes(userId)
                ? selectedIds.filter((id) => id !== userId)
                : [...selectedIds, userId],
        );
    };

    const toggleGroup = (groupId: string) => {
        onSelectedGroupIdsChange(
            selectedGroupIds.includes(groupId)
                ? selectedGroupIds.filter((id) => id !== groupId)
                : [...selectedGroupIds, groupId],
        );
    };

    const options: Array<{
        value: AudienceMode;
        title: string;
        description: string;
        icon: ReactNode;
    }> = [
        {
            value: "all",
            title: t("bots.audienceAllTitle"),
            description: t("bots.audienceAllDesc"),
            icon: <PeopleIcon />,
        },
        {
            value: "members",
            title: t("bots.audienceMembersTitle"),
            description: t("bots.audienceMembersDesc"),
            icon: <SelectedPeopleIcon />,
        },
        {
            value: "admins",
            title: t("bots.audienceAdminsTitle"),
            description: t("bots.audienceAdminsDesc"),
            icon: <ShieldIcon />,
        },
    ];

    return (
        <fieldset className="bot-access" aria-describedby="bot-audience-help">
            <legend>{t("bots.audienceQuestion")}</legend>
            <p id="bot-audience-help" className="bot-editor__helper">
                {t("bots.audienceIntro")}
            </p>

            <div className="bot-access__options">
                {options.map((option) => (
                    <label
                        key={option.value}
                        className="bot-access__option"
                        data-selected={mode === option.value ? "true" : "false"}
                    >
                        <input
                            type="radio"
                            name="bot-audience"
                            value={option.value}
                            checked={mode === option.value}
                            onChange={() => onModeChange(option.value)}
                        />
                        <span className="bot-access__option-icon">{option.icon}</span>
                        <span className="bot-access__option-copy">
                            <strong>{option.title}</strong>
                            <small>{option.description}</small>
                        </span>
                        <span className="bot-access__option-check" aria-hidden="true">
                            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2.2">
                                <path strokeLinecap="round" strokeLinejoin="round" d="m5 10 3 3 7-7" />
                            </svg>
                        </span>
                    </label>
                ))}
            </div>

            {mode === "members" && (
                <div className="bot-members">
                    <div className="bot-members__admin-note">
                        <span className="bot-members__admin-icon"><ShieldIcon /></span>
                        <span>
                            <strong>{t("bots.adminsIncludedTitle")}</strong>
                            <small>{t("bots.adminsIncludedDesc")}</small>
                        </span>
                    </div>

                    <section className="bot-groups" aria-labelledby="bot-groups-title">
                        <header className="bot-groups__head">
                            <div>
                                <h3 id="bot-groups-title">{t("bots.accessGroupsTitle")}</h3>
                                <p>
                                    {t("bots.selectedGroups")
                                        .replace("{selected}", String(selectedGroupIds.length))
                                        .replace("{total}", String(accessGroups.length))}
                                </p>
                            </div>
                            {canManageGroups && (
                                <button type="button" onClick={onManageGroups}>
                                    {t("bots.manageGroups")}
                                </button>
                            )}
                        </header>

                        {groupsLoading && (
                            <div className="bot-groups__state" role="status">{t("bots.groupsLoading")}</div>
                        )}
                        {!groupsLoading && groupsError && (
                            <div className="bot-groups__state bot-groups__state--error" role="alert">
                                <span>{groupsError}</span>
                                <button type="button" onClick={onRetryGroups}>{t("bots.retryGroups")}</button>
                            </div>
                        )}
                        {!groupsLoading && !groupsError && accessGroups.length === 0 && (
                            <div className="bot-groups__empty">
                                <span className="bot-groups__empty-icon"><GroupIcon /></span>
                                <span>
                                    <strong>{t("bots.noGroupsTitle")}</strong>
                                    <small>{t("bots.noGroupsPickerDesc")}</small>
                                </span>
                                {canManageGroups && (
                                    <button type="button" onClick={onManageGroups}>{t("bots.createFirstGroup")}</button>
                                )}
                            </div>
                        )}
                        {!groupsLoading && !groupsError && accessGroups.length > 0 && (
                            <div className="bot-groups__list">
                                {accessGroups.map((group) => {
                                    const selected = selectedGroupIds.includes(group.id);
                                    return (
                                        <label key={group.id} className="bot-group-option" data-selected={selected ? "true" : "false"}>
                                            <input
                                                type="checkbox"
                                                checked={selected}
                                                onChange={() => toggleGroup(group.id)}
                                            />
                                            <span className="bot-group-option__icon"><GroupIcon /></span>
                                            <span className="bot-group-option__copy">
                                                <strong>{group.name}</strong>
                                                <small>
                                                    {group.description || t("bots.groupMemberCount").replace("{n}", String(group.member_count))}
                                                </small>
                                            </span>
                                            <span className="bot-group-option__count">
                                                {t("bots.memberCount").replace("{n}", String(group.member_count))}
                                            </span>
                                        </label>
                                    );
                                })}
                            </div>
                        )}
                        <p className="bot-editor__helper">{t("bots.accessGroupsHelp")}</p>
                    </section>

                    <div className="bot-members__divider">
                        <span>{t("bots.directMembersTitle")}</span>
                        <small>{t("bots.directMembersDesc")}</small>
                    </div>

                    <div className="bot-members__toolbar">
                        <div>
                            <label htmlFor="bot-member-search">{t("bots.memberSearchLabel")}</label>
                            <p>{t("bots.selectedMembers").replace("{n}", String(selectedIds.length))}</p>
                        </div>
                        {selectedIds.length > 0 && (
                            <button type="button" onClick={() => onSelectedIdsChange([])}>
                                {t("bots.clearSelection")}
                            </button>
                        )}
                    </div>

                    <div className="bot-members__search">
                        <span><SearchIcon /></span>
                        <input
                            id="bot-member-search"
                            type="search"
                            value={searchQuery}
                            onChange={(event) => onSearchQueryChange(event.target.value)}
                            placeholder={t("bots.memberSearchPlaceholder")}
                            autoComplete="off"
                        />
                    </div>

                    <div className="bot-members__list" aria-busy={membersLoading}>
                        {membersLoading && (
                            <div className="bot-members__state" role="status">{t("bots.membersLoading")}</div>
                        )}
                        {!membersLoading && membersError && (
                            <div className="bot-members__state bot-members__state--error" role="alert">
                                <strong>{membersError}</strong>
                                <button type="button" onClick={onRetryMembers}>{t("bots.retryMembers")}</button>
                            </div>
                        )}
                        {!membersLoading && !membersError && membersLoaded && eligibleMembers.length === 0 && (
                            <div className="bot-members__state">
                                <strong>{t("bots.noEligibleMembers")}</strong>
                                <span>{t("bots.noEligibleMembersDesc")}</span>
                            </div>
                        )}
                        {!membersLoading && !membersError && membersLoaded && eligibleMembers.length > 0 && filteredMembers.length === 0 && (
                            <div className="bot-members__state">
                                <strong>{t("bots.noMemberResults")}</strong>
                                <span>{t("bots.tryOther")}</span>
                            </div>
                        )}
                        {!membersLoading && !membersError && filteredMembers.map((member) => {
                            const selected = selectedIds.includes(member.user_id);
                            return (
                                <label key={member.user_id} className="bot-member-row" data-selected={selected ? "true" : "false"}>
                                    <input
                                        type="checkbox"
                                        checked={selected}
                                        onChange={() => toggleMember(member.user_id)}
                                    />
                                    <span className="bot-member-row__avatar" aria-hidden="true">
                                        {(member.first_name?.[0] || member.email[0] || "?").toLocaleUpperCase()}
                                    </span>
                                    <span className="bot-member-row__copy">
                                        <strong>{memberName(member)}</strong>
                                        <small>{member.email}</small>
                                    </span>
                                    <span className="bot-member-row__state">
                                        {selected ? t("bots.memberSelected") : t("bots.memberSelect")}
                                    </span>
                                </label>
                            );
                        })}
                    </div>

                    <p className={`bot-editor__helper ${error ? "bot-editor__helper--error" : ""}`} role={error ? "alert" : undefined}>
                        {error || t("bots.memberSelectionHelp")}
                    </p>
                </div>
            )}
        </fieldset>
    );
}
